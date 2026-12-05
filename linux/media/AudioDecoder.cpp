#include "media/AudioDecoder.h"

#include "common/Log.h"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/channel_layout.h>
#include <libavutil/opt.h>
#include <libswresample/swresample.h>
}

#include <algorithm>
#include <cmath>
#include <format>

namespace veyra::lnx::media {
namespace {
constexpr const char* kComponent = "audio-decode";

std::string averror(int code)
{
    char buffer[AV_ERROR_MAX_STRING_SIZE]{};
    av_strerror(code, buffer, sizeof(buffer));
    return buffer;
}
} // namespace

AudioDecoder::~AudioDecoder() { close(); }

bool AudioDecoder::setupResampler(const AVChannelLayout& layout, int rate, int format)
{
    swr_free(&swr_);
    av_channel_layout_uninit(&swrLayout_);
    swrRate_ = 0;
    swrFormat_ = -1;
    AVChannelLayout stereo = AV_CHANNEL_LAYOUT_STEREO;
    if (swr_alloc_set_opts2(&swr_, &stereo, AV_SAMPLE_FMT_FLT, int(rate_), &layout, AVSampleFormat(format), rate, 0, nullptr) < 0 ||
        swr_init(swr_) < 0) {
        swr_free(&swr_);
        return false;
    }
    if (av_channel_layout_copy(&swrLayout_, &layout) < 0) return false;
    swrRate_ = rate;
    swrFormat_ = format;
    return true;
}

void AudioDecoder::close()
{
    swr_free(&swr_);
    av_channel_layout_uninit(&swrLayout_);
    swrRate_ = 0;
    swrFormat_ = -1;
    av_frame_free(&frame_);
    av_packet_free(&packet_);
    avcodec_free_context(&codec_);
    avformat_close_input(&format_);
    streamIndex_ = -1;
    draining_ = false;   // the engine reuses this decoder for the next file
    trimBefore_ = -1;
}

bool AudioDecoder::open(const std::string& path, std::string& error)
{
    close();
    int r = avformat_open_input(&format_, path.c_str(), nullptr, nullptr);
    if (r < 0) {
        error = "open: " + averror(r);
        return false;
    }
    if ((r = avformat_find_stream_info(format_, nullptr)) < 0) {
        error = "stream info: " + averror(r);
        close();
        return false;
    }
    const AVCodec* decoder = nullptr;
    streamIndex_ = av_find_best_stream(format_, AVMEDIA_TYPE_AUDIO, -1, -1, &decoder, 0);
    if (streamIndex_ < 0 || !decoder) {
        error.clear(); // no audio: not an error
        close();
        return false;
    }
    // Only the audio stream is read by this demuxer.
    for (unsigned i = 0; i < format_->nb_streams; ++i)
        format_->streams[i]->discard = int(i) == streamIndex_ ? AVDISCARD_DEFAULT : AVDISCARD_ALL;
    AVStream* stream = format_->streams[streamIndex_];
    codec_ = avcodec_alloc_context3(decoder);
    if (!codec_ || avcodec_parameters_to_context(codec_, stream->codecpar) < 0) {
        error = "codec context";
        close();
        return false;
    }
    codec_->pkt_timebase = stream->time_base;
    if ((r = avcodec_open2(codec_, decoder, nullptr)) < 0) {
        error = std::format("open {}: {}", decoder->name, averror(r));
        close();
        return false;
    }
    timeBase_ = av_q2d(stream->time_base);
    startOffset_ = format_->start_time != AV_NOPTS_VALUE ? double(format_->start_time) / AV_TIME_BASE : 0.0;
    rate_ = uint32_t(codec_->sample_rate);
    if (!setupResampler(codec_->ch_layout, codec_->sample_rate, codec_->sample_fmt)) {
        error = "swresample init";
        close();
        return false;
    }
    packet_ = av_packet_alloc();
    frame_ = av_frame_alloc();
    char layout[64]{};
    av_channel_layout_describe(&codec_->ch_layout, layout, sizeof(layout));
    description_ = std::format("{} {} Hz {} -> float stereo", decoder->name, rate_, layout);
    log::info(kComponent, description_);
    nextPts_ = stream->start_time != AV_NOPTS_VALUE ? stream->start_time * timeBase_ - startOffset_ : 0.0;
    return true;
}

bool AudioDecoder::seek(double seconds)
{
    if (!format_) return false;
    const int64_t target = int64_t((seconds + startOffset_) * AV_TIME_BASE);
    const int r = avformat_seek_file(format_, -1, INT64_MIN, target, target, 0);
    if (r < 0) {
        log::warn(kComponent, std::format("seek {:.2f}s: {}", seconds, averror(r)));
        return false;
    }
    avcodec_flush_buffers(codec_);
    setupResampler(codec_->ch_layout, codec_->sample_rate, codec_->sample_fmt);   // drops buffered samples
    draining_ = false;
    trimBefore_ = seconds;
    nextPts_ = seconds;
    return true;
}

bool AudioDecoder::convert(AVFrame* frame, AudioChunk& out)
{
    double pts = nextPts_;
    if (frame->best_effort_timestamp != AV_NOPTS_VALUE) pts = frame->best_effort_timestamp * timeBase_ - startOffset_;
    // A stream may change layout or rate mid-file (broadcast 5.1 <-> stereo, HE-AAC): swresample
    // would read planes the frame does not have. Rebuild it for the frame (output stays rate_).
    if (!swr_ || frame->sample_rate != swrRate_ || frame->format != swrFormat_ ||
        av_channel_layout_compare(&frame->ch_layout, &swrLayout_) != 0) {
        if (frame->ch_layout.nb_channels <= 0 || frame->sample_rate <= 0 ||
            !setupResampler(frame->ch_layout, frame->sample_rate, frame->format)) return false;
    }
    const int maxOut = swr_get_out_samples(swr_, frame->nb_samples);
    out.samples.resize(size_t(std::max(maxOut, 0)) * kChannels);
    uint8_t* dst = reinterpret_cast<uint8_t*>(out.samples.data());
    const int got = swr_convert(swr_, &dst, maxOut, const_cast<const uint8_t**>(frame->extended_data), frame->nb_samples);
    if (got < 0) return false;
    out.samples.resize(size_t(got) * kChannels);
    out.ptsSeconds = pts;
    nextPts_ = pts + double(got) / rate_;
    if (trimBefore_ >= 0) {
        const double end = nextPts_;
        if (end <= trimBefore_) {
            out.samples.clear();
        } else {
            const size_t skip = size_t(std::max(0.0, std::floor((trimBefore_ - pts) * rate_)));
            if (skip > 0) {
                out.samples.erase(out.samples.begin(), out.samples.begin() + std::min(out.samples.size(), skip * kChannels));
                out.ptsSeconds = pts + double(skip) / rate_;
            }
            trimBefore_ = -1;
        }
    }
    return true;
}

AudioDecoder::Result AudioDecoder::next(AudioChunk& out)
{
    if (!codec_) return Result::End;
    for (;;) {
        int r = avcodec_receive_frame(codec_, frame_);
        if (r == 0) {
            const bool ok = convert(frame_, out);
            av_frame_unref(frame_);
            if (!ok) return Result::Error;
            if (out.samples.empty()) continue; // trimmed away by an accurate seek
            return Result::Chunk;
        }
        if (r == AVERROR_EOF) return Result::End;
        if (r != AVERROR(EAGAIN)) {
            log::error(kComponent, "receive: " + averror(r));
            return Result::Error;
        }
        if (draining_) return Result::End;
        r = av_read_frame(format_, packet_);
        if (r == AVERROR_EOF) {
            draining_ = true;
            avcodec_send_packet(codec_, nullptr);
            continue;
        }
        if (r < 0) {
            log::error(kComponent, "read: " + averror(r));
            return Result::Error;
        }
        if (packet_->stream_index == streamIndex_) {
            r = avcodec_send_packet(codec_, packet_);
            if (r < 0 && r != AVERROR(EAGAIN)) log::warn(kComponent, "send: " + averror(r)); // corrupt packet: skip it
        }
        av_packet_unref(packet_);
    }
}

} // namespace veyra::lnx::media
