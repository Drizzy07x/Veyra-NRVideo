// SPDX-License-Identifier: GPL-3.0-only
#include "app/LiveRecorder.h"

#include "common/Log.h"
#include "media/VideoEncoder.h"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/channel_layout.h>
#include <libavutil/opt.h>
#include <libswresample/swresample.h>
}

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <format>

namespace veyra::lnx::app {
namespace {

constexpr const char* kComponent = "record";
constexpr size_t kMaxVideoQueue = 4;          // frames waiting for the encoder
constexpr uint32_t kAudioRate = 48000;
constexpr size_t kMaxAudioQueueFrames = kAudioRate * 2; // 2 s of PCM waiting
constexpr int kTimeBase = 90000;
constexpr int64_t kAudioPadThreshold = kAudioRate / 20;  // 50 ms gap -> silence
constexpr int64_t kAudioDropThreshold = kAudioRate / 4;  // 250 ms overlap -> drop
constexpr double kAudioStarvedSeconds = 0.5;             // no sound this long behind the picture -> silence


std::string stamp()
{
    const std::time_t now = std::time(nullptr);
    std::tm local{};
    localtime_r(&now, &local);
    char text[32];
    std::strftime(text, sizeof(text), "%Y%m%d-%H%M%S", &local);
    return text;
}

// One output file: video encoder + AAC + fragmented MP4.
struct OutputFile {
    AVFormatContext* format = nullptr;
    AVStream* video = nullptr;
    AVStream* audio = nullptr;
    media::VideoEncoder encoder;
    AVCodecContext* aac = nullptr;
    AVFrame* audioFrame = nullptr;
    AVPacket* audioPacket = nullptr;
    std::string path;
    uint32_t width = 0, height = 0;
    std::chrono::steady_clock::time_point origin;
    int64_t lastPts = -1;
    // Audio timeline in samples since `origin`: everything before `placed`
    // has been decided (sound or silence); `fifo` holds what is not encoded yet.
    int64_t placed = 0;
    int64_t encodedSamples = 0;
    std::vector<float> fifo; // interleaved stereo
    bool headerWritten = false;

    ~OutputFile() { release(); }

    void release()
    {
        if (aac) avcodec_free_context(&aac);
        if (audioFrame) av_frame_free(&audioFrame);
        if (audioPacket) av_packet_free(&audioPacket);
        encoder.close();
        if (format) {
            if (!(format->oformat->flags & AVFMT_NOFILE)) avio_closep(&format->pb);
            avformat_free_context(format);
            format = nullptr;
        }
    }

    bool open(const std::string& file, uint32_t w, uint32_t h, const RecordingOptions& options, std::string& error)
    {
        path = file;
        width = w;
        height = h;
        if (avformat_alloc_output_context2(&format, nullptr, "mp4", file.c_str()) < 0 || !format) {
            error = "mp4 muxer unavailable";
            return false;
        }
        media::EncoderRequest q;
        if (!options.encoder.empty()) q.candidates = {options.encoder};
        else q.candidates = {"av1_vaapi", "libsvtav1", "libopenh264", "libvpx-vp9"};
        q.explicitChoice = !options.encoder.empty();
        q.width = w;
        q.height = h;
        q.frameRate = {60, 1}; // VFR stream; the nominal rate only sizes the GOP and bitrate
        q.timeBase = kTimeBase;
        q.quality = options.quality;
        q.realtime = true;
        q.container = format->oformat;
        q.label = kComponent;
        if (!encoder.open(q, error)) return false;
        video = avformat_new_stream(format, nullptr);
        avcodec_parameters_from_context(video->codecpar, encoder.context());
        video->time_base = {1, kTimeBase};
        if (options.audio) {
            const AVCodec* codec = avcodec_find_encoder(AV_CODEC_ID_AAC);
            if (!codec) {
                log::warn(kComponent, "no AAC encoder in this FFmpeg; recording without sound");
            } else {
                aac = avcodec_alloc_context3(codec);
                aac->sample_rate = int(kAudioRate);
                av_channel_layout_default(&aac->ch_layout, 2);
                aac->sample_fmt = AV_SAMPLE_FMT_FLTP;
                aac->bit_rate = 192000;
                aac->time_base = {1, int(kAudioRate)};
                if (format->oformat->flags & AVFMT_GLOBALHEADER) aac->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
                if (const int r = avcodec_open2(aac, codec, nullptr); r < 0) {
                    log::warn(kComponent, "AAC encoder: " + media::averrorText(r) + "; recording without sound");
                    avcodec_free_context(&aac);
                } else {
                    audio = avformat_new_stream(format, nullptr);
                    avcodec_parameters_from_context(audio->codecpar, aac);
                    audio->time_base = aac->time_base;
                    audioFrame = av_frame_alloc();
                    audioPacket = av_packet_alloc();
                }
            }
        }
        if (const int r = avio_open(&format->pb, file.c_str(), AVIO_FLAG_WRITE); r < 0) {
            error = "open " + file + ": " + media::averrorText(r);
            return false;
        }
        AVDictionary* opts = nullptr;
        av_dict_set(&opts, "movflags", "frag_keyframe+empty_moov+default_base_moof", 0);
        const int r = avformat_write_header(format, &opts);
        av_dict_free(&opts);
        if (r < 0) {
            error = "write header: " + media::averrorText(r);
            return false;
        }
        headerWritten = true;
        log::info(kComponent, std::format("file {} ({}x{}, {}{})", file, w, h, encoder.name(), audio ? " + AAC 48 kHz" : ""));
        return true;
    }

    bool writeVideo(AVPacket* p, std::string& error)
    {
        av_packet_rescale_ts(p, encoder.context()->time_base, video->time_base);
        p->stream_index = video->index;
        if (const int r = av_interleaved_write_frame(format, p); r < 0) {
            error = "write: " + media::averrorText(r);
            return false;
        }
        return true;
    }

    bool encodeVideo(const uint8_t* nv12, std::chrono::steady_clock::time_point presented, std::string& error)
    {
        int64_t pts = std::llround(std::chrono::duration<double>(presented - origin).count() * kTimeBase);
        if (pts <= lastPts) pts = lastPts + 1;
        lastPts = pts;
        return encoder.encodeNv12(nv12, pts, [&](AVPacket* p) { return writeVideo(p, error); }, error);
    }

    // Encodes whole AAC frames from the FIFO (all of it, zero-padded, when `final`).
    bool encodeAudio(bool final, std::string& error)
    {
        if (!aac) {
            fifo.clear();
            return true;
        }
        const size_t frameSize = aac->frame_size > 0 ? size_t(aac->frame_size) : 1024;
        size_t offset = 0;
        while (fifo.size() / 2 - offset >= frameSize || (final && fifo.size() / 2 > offset)) {
            const size_t n = std::min(frameSize, fifo.size() / 2 - offset);
            av_frame_unref(audioFrame);
            audioFrame->nb_samples = int(frameSize);
            audioFrame->format = AV_SAMPLE_FMT_FLTP;
            audioFrame->sample_rate = int(kAudioRate);
            av_channel_layout_copy(&audioFrame->ch_layout, &aac->ch_layout);
            if (av_frame_get_buffer(audioFrame, 0) < 0) {
                error = "audio frame";
                return false;
            }
            auto* left = reinterpret_cast<float*>(audioFrame->data[0]);
            auto* right = reinterpret_cast<float*>(audioFrame->data[1]);
            for (size_t i = 0; i < frameSize; ++i) {
                left[i] = i < n ? fifo[(offset + i) * 2] : 0.0f;
                right[i] = i < n ? fifo[(offset + i) * 2 + 1] : 0.0f;
            }
            audioFrame->pts = encodedSamples;
            encodedSamples += int64_t(frameSize);
            offset += n;
            if (!sendAudio(audioFrame, error)) return false;
        }
        fifo.erase(fifo.begin(), fifo.begin() + std::ptrdiff_t(offset * 2));
        if (final && !sendAudio(nullptr, error)) return false;
        return true;
    }

    bool sendAudio(AVFrame* frame, std::string& error)
    {
        if (const int r = avcodec_send_frame(aac, frame); r < 0 && r != AVERROR_EOF) {
            error = "AAC: " + media::averrorText(r);
            return false;
        }
        for (;;) {
            const int r = avcodec_receive_packet(aac, audioPacket);
            if (r == AVERROR(EAGAIN) || r == AVERROR_EOF) return true;
            if (r < 0) {
                error = "AAC: " + media::averrorText(r);
                return false;
            }
            av_packet_rescale_ts(audioPacket, aac->time_base, audio->time_base);
            audioPacket->stream_index = audio->index;
            if (const int w = av_interleaved_write_frame(format, audioPacket); w < 0) {
                error = "write: " + media::averrorText(w);
                return false;
            }
        }
    }

    // Silence up to `target` samples on the timeline.
    bool padTo(int64_t target, std::string& error)
    {
        while (placed < target) {
            const int64_t n = std::min<int64_t>(target - placed, kAudioRate);
            fifo.insert(fifo.end(), size_t(n) * 2, 0.0f);
            placed += n;
            if (!encodeAudio(false, error)) return false;
        }
        return true;
    }

    // 48 kHz stereo PCM that starts `at` on the file clock.
    bool placeAudio(const float* pcm, size_t frames, double at, std::string& error)
    {
        if (!aac) return true;
        int64_t target = std::llround(at * kAudioRate);
        size_t skip = 0;
        if (target < 0) { // before the file's first frame
            skip = size_t(std::min<int64_t>(-target, int64_t(frames)));
            target = 0;
        }
        if (target > placed + kAudioPadThreshold && !padTo(target, error)) return false;
        if (target < placed - kAudioDropThreshold) // overlap (clock step): keep the timeline, drop the repeat
            skip = std::max(skip, size_t(std::min<int64_t>(placed - target, int64_t(frames))));
        if (skip >= frames) return true;
        fifo.insert(fifo.end(), pcm + skip * 2, pcm + frames * 2);
        placed += int64_t(frames - skip);
        return encodeAudio(false, error);
    }

    bool finish(std::string& error)
    {
        bool ok = encoder.flush([&](AVPacket* p) { return writeVideo(p, error); }, error);
        if (aac) ok = encodeAudio(true, error) && ok;
        if (headerWritten) ok = av_write_trailer(format) >= 0 && ok;
        release();
        return ok;
    }
};

} // namespace

LiveRecorder::~LiveRecorder() { destroy(); }

bool LiveRecorder::create(gfx::VulkanContext& context, const std::string& shaderDir, std::string& error)
{
    sink_ = [this](const uint8_t* nv12, uint32_t w, uint32_t h, Clock::time_point presented) { enqueue(nv12, w, h, presented); };
    ready_ = readback_.create(context, shaderDir, error);
    return ready_;
}

void LiveRecorder::destroy()
{
    stop();
    if (thread_.joinable()) thread_.join();
    readback_.destroy();
    ready_ = false;
}

bool LiveRecorder::start(const RecordingOptions& options, std::string& error)
{
    if (!ready_) {
        error = "recorder has no GPU";
        return false;
    }
    if (armed_) return true;
    {
        std::lock_guard lock(mutex_);
        if (status_.finishing) {
            error = "the previous recording is still being finished";
            return false;
        }
    }
    if (thread_.joinable()) thread_.join();
    std::error_code ec;
    std::filesystem::create_directories(options.directory, ec);
    if (!std::filesystem::is_directory(options.directory, ec)) {
        error = "cannot create " + options.directory;
        return false;
    }
    {
        std::lock_guard lock(mutex_);
        status_ = {};
        status_.active = true;
        status_.finishing = true;
        stopping_ = false;
        video_.clear();
        audio_.clear();
        audioFrames_ = 0;
    }
    readback_.reset();
    armed_ = true;
    thread_ = std::thread([this, options] { worker(options); });
    log::info(kComponent, "recording to " + options.directory);
    return true;
}

void LiveRecorder::stop()
{
    if (!armed_.exchange(false)) return;
    // Frames already converted on the GPU belong to the recording.
    if (ready_) readback_.flush(sink_);
    {
        std::lock_guard lock(mutex_);
        stopping_ = true;
        status_.active = false;
    }
    wake_.notify_all();
}

RecordingStatus LiveRecorder::status() const
{
    std::lock_guard lock(mutex_);
    return status_;
}

void LiveRecorder::setError(const std::string& error)
{
    log::error(kComponent, error);
    std::lock_guard lock(mutex_);
    status_.failed = true;
    status_.error = error;
    status_.active = false;
    stopping_ = true;
    armed_ = false;
    wake_.notify_all();
}

void LiveRecorder::enqueue(const uint8_t* nv12, uint32_t width, uint32_t height, Clock::time_point presented)
{
    const size_t bytes = size_t(width) * height * 3 / 2;
    std::unique_lock lock(mutex_);
    if (video_.size() >= kMaxVideoQueue) {
        ++status_.dropped;
        return;
    }
    std::vector<uint8_t> data;
    if (!spare_.empty()) {
        data = std::move(spare_.back());
        spare_.pop_back();
    }
    lock.unlock();
    data.resize(bytes);
    std::memcpy(data.data(), nv12, bytes);
    lock.lock();
    video_.push_back({std::move(data), width, height, presented});
    lock.unlock();
    wake_.notify_one();
}

void LiveRecorder::record(const gfx::CommandFrame& frame, gfx::Image& display)
{
    if (!armed_ || !ready_) return;
    const uint32_t w = display.width & ~1u, h = display.height & ~1u;
    if (w < 16 || h < 16) return;
    // An odd presented size is cropped by one row/column (RgbToNv12 reads 1:1 when the
    // source is at least the output size), never rescaled.
    gfx::Image& source = display;
    if (!readback_.record(frame, source, w, h, sink_)) setError("recording conversion failed");
}

void LiveRecorder::pcm(const float* interleaved, size_t frames, uint32_t rate, uint32_t channels, Clock::time_point heard)
{
    if (!armed_ || !frames || !rate || channels == 0) return;
    {
        std::lock_guard lock(mutex_);
        if (stopping_) return;
        // Bounded: the oldest sound goes first when the encoder is behind.
        while (audioFrames_ > kMaxAudioQueueFrames && !audio_.empty()) {
            audioFrames_ -= audio_.front().samples.size() / audio_.front().channels;
            audio_.pop_front();
        }
        audio_.push_back({std::vector<float>(interleaved, interleaved + frames * channels), rate, channels, heard});
        audioFrames_ += frames;
    }
    wake_.notify_one();
}

void LiveRecorder::worker(RecordingOptions options)
{
    std::unique_ptr<OutputFile> file;
    SwrContext* swr = nullptr;
    uint32_t swrRate = 0, swrChannels = 0;
    std::vector<float> resampled;
    std::string error;
    uint32_t fileIndex = 0;
    const std::string base = (std::filesystem::path(options.directory) / ("Veyra-" + stamp())).string();
    Clock::time_point lastSound{};
    bool failed = false;

    auto finishFile = [&]() {
        if (!file) return;
        std::string e;
        const bool ok = file->finish(e);
        log::write(ok ? log::Level::Info : log::Level::Error, kComponent,
            std::format("{} {}{}", ok ? "finished" : "finish failed:", file->path, ok ? "" : " " + e));
        file.reset();
    };

    for (;;) {
        std::deque<VideoFrame> videos;
        std::deque<AudioBlock> audios;
        bool stop = false;
        {
            std::unique_lock lock(mutex_);
            wake_.wait_for(lock, std::chrono::milliseconds(200),
                [&] { return stopping_ || !video_.empty() || !audio_.empty(); });
            videos.swap(video_);
            audios.swap(audio_);
            audioFrames_ = 0;
            stop = stopping_;
        }
        // Sound first: it is placed by its own timestamps, and the starvation
        // rule below only fills what no sound covered.
        for (AudioBlock& block : audios) {
            if (!file || failed) continue;
            lastSound = block.heard;
            const size_t frames = block.samples.size() / block.channels;
            if (block.rate != swrRate || block.channels != swrChannels) {
                swr_free(&swr);
                AVChannelLayout in{}, out{};
                av_channel_layout_default(&in, int(block.channels));
                av_channel_layout_default(&out, 2);
                if (swr_alloc_set_opts2(&swr, &out, AV_SAMPLE_FMT_FLT, int(kAudioRate), &in, AV_SAMPLE_FMT_FLT,
                        int(block.rate), 0, nullptr) < 0 || swr_init(swr) < 0) {
                    swr_free(&swr);
                    log::warn(kComponent, std::format("no resampler for {} Hz x{}", block.rate, block.channels));
                    continue;
                }
                swrRate = block.rate;
                swrChannels = block.channels;
            }
            const int capacity = swr_get_out_samples(swr, int(frames));
            resampled.resize(size_t(std::max(capacity, 0)) * 2);
            auto* outPtr = reinterpret_cast<uint8_t*>(resampled.data());
            const auto* inPtr = reinterpret_cast<const uint8_t*>(block.samples.data());
            const int produced = swr_convert(swr, &outPtr, capacity, &inPtr, int(frames));
            if (produced <= 0) continue;
            const double at = std::chrono::duration<double>(block.heard - file->origin).count();
            if (!file->placeAudio(resampled.data(), size_t(produced), at, error)) {
                failed = true;
                setError("recording audio: " + error);
            }
        }
        for (VideoFrame& v : videos) {
            if (!failed) {
                if (!file || file->width != v.width || file->height != v.height) {
                    const bool resized = bool(file);
                    finishFile();
                    ++fileIndex;
                    const std::string path = fileIndex == 1 ? base + ".mp4" : std::format("{}-{}.mp4", base, fileIndex);
                    file = std::make_unique<OutputFile>();
                    file->origin = v.presented;
                    if (!file->open(path, v.width, v.height, options, error)) {
                        failed = true;
                        file.reset();
                        setError("recording: " + error);
                    } else {
                        if (resized) log::info(kComponent, std::format("picture size changed to {}x{}: new file", v.width, v.height));
                        std::lock_guard lock(mutex_);
                        status_.path = path;
                        status_.encoder = file->encoder.description();
                        status_.files = fileIndex;
                        if (fileIndex == 1) firstFrame_ = v.presented;
                    }
                }
                if (file && !failed) {
                    // Sound starved (nothing playing, paused source, capture without audio):
                    // keep the track continuous with silence a little behind the picture.
                    const double at = std::chrono::duration<double>(v.presented - file->origin).count();
                    const bool starved = lastSound == Clock::time_point{} ||
                                         std::chrono::duration<double>(v.presented - lastSound).count() > kAudioStarvedSeconds;
                    if (starved && !file->padTo(std::llround((at - kAudioStarvedSeconds) * kAudioRate), error)) {
                        failed = true;
                        setError("recording audio: " + error);
                    } else if (!file->encodeVideo(v.nv12.data(), v.presented, error)) {
                        failed = true;
                        setError("recording: " + error);
                    } else {
                        std::lock_guard lock(mutex_);
                        ++status_.frames;
                        status_.seconds = std::chrono::duration<double>(v.presented - firstFrame_).count();
                    }
                }
            }
            std::lock_guard lock(mutex_);
            if (spare_.size() < kMaxVideoQueue + 2) spare_.push_back(std::move(v.nv12));
        }
        if (stop) break;
    }
    finishFile();
    swr_free(&swr);
    std::lock_guard lock(mutex_);
    spare_.clear();
    status_.active = false;
    status_.finishing = false;
    log::info(kComponent, std::format("recording stopped: {} frames, {} skipped, {} file(s)", status_.frames,
        status_.dropped, status_.files));
}

} // namespace veyra::lnx::app
