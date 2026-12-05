#include "media/AudioOutput.h"

#include "common/Log.h"

#include <pipewire/pipewire.h>
#include <spa/param/audio/format-utils.h>
#include <spa/utils/result.h>

#include <algorithm>
#include <cstring>
#include <format>
#include <mutex>

namespace veyra::lnx::media {
namespace {
constexpr const char* kComponent = "audio-out";

void onProcess(void* data) { static_cast<AudioOutput*>(data)->process(); }

void onStateChanged(void* data, pw_stream_state old, pw_stream_state state, const char* error)
{
    auto* self = static_cast<AudioOutput*>(data);
    if (state == PW_STREAM_STATE_ERROR) {
        log::error(kComponent, std::string("stream error: ") + (error ? error : "?"));
        self->lost_ = true;
    } else {
        log::trace(kComponent, std::string("stream state ") + pw_stream_state_as_string(state));
        if (state == PW_STREAM_STATE_STREAMING) self->streamed_ = true;
        // Dropped by the graph after it was running (the daemon went away).
        if (state == PW_STREAM_STATE_UNCONNECTED && (old == PW_STREAM_STATE_PAUSED || old == PW_STREAM_STATE_STREAMING))
            self->lost_ = true;
    }
}

const pw_stream_events kEvents = [] {
    pw_stream_events e{};
    e.version = PW_VERSION_STREAM_EVENTS;
    e.state_changed = onStateChanged;
    e.process = onProcess;
    return e;
}();

std::once_flag gInit;
} // namespace

AudioOutput::~AudioOutput() { close(); }

bool AudioOutput::open(uint32_t rate, uint32_t channels, const std::string& mediaName, std::string& error, uint32_t latencyFrames)
{
    std::lock_guard life(lifeMutex_);
    {
        // New media starts unpaused, with no clock: a pause of the previous media must not
        // carry over (the stream would stay inactive and clock() would report its position).
        std::lock_guard lock(mutex_);
        paused_ = false;
        frozenValid_ = false;
        clockValid_ = false;
    }
    failedReopens_ = 0;
    wanted_ = openLocked(rate, channels, mediaName, error, latencyFrames);
    return wanted_;
}

void AudioOutput::close()
{
    std::lock_guard life(lifeMutex_);
    wanted_ = false;
    closeLocked();
}

void AudioOutput::maintain()
{
    if (!lost_) return;
    std::lock_guard life(lifeMutex_);
    if (!wanted_ || !lost_) return;
    const auto now = Clock::now();
    if (streamed_) failedReopens_ = 0;   // the stream ran before it was lost
    if (now - lastReopen_ < std::chrono::seconds(1u << failedReopens_)) return;
    lastReopen_ = now;
    failedReopens_ = std::min(failedReopens_ + 1, 5u);   // cleared once this one streams
    log::warn(kComponent, "PipeWire stream lost; reopening");
    std::string error;
    const std::string name = mediaName_;
    if (!openLocked(rate_, channels_, name, error, latencyFrames_)) {
        log::warn(kComponent, "reopen failed: " + error);
        // Writers keep waiting for the next attempt instead of returning at once (a file's
        // audio thread would otherwise decode to the end in a busy loop, dropping it all).
        std::lock_guard lock(mutex_);
        closing_ = false;
        lost_ = true;
        return;
    }
    bool paused;
    {
        std::lock_guard lock(mutex_);
        paused = paused_;
    }
    if (paused) {
        pw_thread_loop_lock(loop_);
        pw_stream_set_active(stream_, false);
        pw_thread_loop_unlock(loop_);
    }
}

bool AudioOutput::openLocked(uint32_t rate, uint32_t channels, const std::string& mediaName, std::string& error, uint32_t latencyFrames)
{
    closeLocked();
    lost_ = false;
    streamed_ = false;
    mediaName_ = mediaName;
    latencyFrames_ = latencyFrames;
    std::call_once(gInit, [] { pw_init(nullptr, nullptr); });
    {
        // pushLive (CaptureAudio's PipeWire thread) runs during a reopen.
        std::lock_guard lock(mutex_);
        rate_ = rate;
        channels_ = channels;
        closing_ = false;
    }
    loop_ = pw_thread_loop_new("veyra-audio", nullptr);
    if (!loop_) {
        error = "pw_thread_loop_new failed";
        return false;
    }
    pw_properties* props = pw_properties_new(PW_KEY_MEDIA_TYPE, "Audio", PW_KEY_MEDIA_CATEGORY, "Playback",
        PW_KEY_MEDIA_ROLE, "Movie", PW_KEY_APP_NAME, "Veyra", PW_KEY_APP_ICON_NAME, "io.github.veyra.Veyra",
        PW_KEY_MEDIA_NAME, mediaName.c_str(), nullptr);
    // ~20 ms quantum hint; the graph decides.
    pw_properties_setf(props, PW_KEY_NODE_LATENCY, "%u/%u", latencyFrames ? latencyFrames : std::max(256u, rate / 50), rate);
    stream_ = pw_stream_new_simple(pw_thread_loop_get_loop(loop_), "Veyra playback", props, &kEvents, this);
    if (!stream_) {
        error = "pw_stream_new_simple failed (is PipeWire running?)";
        closeLocked();
        return false;
    }
    uint8_t buffer[1024];
    spa_pod_builder builder = SPA_POD_BUILDER_INIT(buffer, sizeof(buffer));
    spa_audio_info_raw info{};
    info.format = SPA_AUDIO_FORMAT_F32;
    info.rate = rate;
    info.channels = channels;
    if (channels == 2) {
        info.position[0] = SPA_AUDIO_CHANNEL_FL;
        info.position[1] = SPA_AUDIO_CHANNEL_FR;
    }
    const spa_pod* params[1] = {spa_format_audio_raw_build(&builder, SPA_PARAM_EnumFormat, &info)};
    const int r = pw_stream_connect(stream_, PW_DIRECTION_OUTPUT, PW_ID_ANY,
        pw_stream_flags(PW_STREAM_FLAG_AUTOCONNECT | PW_STREAM_FLAG_MAP_BUFFERS | PW_STREAM_FLAG_RT_PROCESS), params, 1);
    if (r < 0) {
        error = std::format("pw_stream_connect: {}", spa_strerror(r));
        closeLocked();
        return false;
    }
    if (pw_thread_loop_start(loop_) < 0) {
        error = "pw_thread_loop_start failed";
        closeLocked();
        return false;
    }
    log::info(kComponent, std::format("PipeWire stream {} Hz x{} float, queue {:.0f} ms", rate, channels, kQueueSeconds * 1000));
    return true;
}

void AudioOutput::closeLocked()
{
    {
        std::lock_guard lock(mutex_);
        closing_ = true;
        blocks_.clear();
        queuedFrames_ = 0;
        clockValid_ = false;
    }
    space_.notify_all();
    if (loop_) pw_thread_loop_stop(loop_);
    if (stream_) pw_stream_destroy(stream_);
    if (loop_) pw_thread_loop_destroy(loop_);
    stream_ = nullptr;
    loop_ = nullptr;
    if (underruns_) log::info(kComponent, std::format("closed after {} underrun callbacks", underruns_));
    underruns_ = 0;
}

bool AudioOutput::write(std::vector<float> samples, double pts, uint64_t generation)
{
    if (samples.empty()) return true;
    std::unique_lock lock(mutex_);
    if (!channels_) return false;
    const size_t frames = samples.size() / channels_;
    const size_t capacity = size_t(kQueueSeconds * rate_);
    // A lost stream never drains: give up the chunk so the writer can call maintain().
    while (!space_.wait_for(lock, std::chrono::milliseconds(250),
        [&] { return closing_ || generation != generation_ || queuedFrames_ + frames <= capacity || blocks_.empty(); })) {
        if (lost_) return false;
    }
    if (closing_ || generation != generation_) return false;
    queuedFrames_ += frames;
    blocks_.push_back({std::move(samples), 0, pts});
    return true;
}

void AudioOutput::pushLive(const float* interleaved, size_t frames, double keepSeconds)
{
    if (!frames) return;
    std::lock_guard lock(mutex_);
    if (closing_ || !channels_) return;
    const size_t keep = size_t(std::max(0.0, keepSeconds) * rate_);
    const size_t tolerance = rate_ / 100;   // 10 ms
    if (queuedFrames_ + frames + tolerance < keep) {
        // Below the delay (start, or the picture fell further behind): silence fills the gap.
        const size_t gap = keep - queuedFrames_ - frames;
        blocks_.push_back({std::vector<float>(gap * channels_, 0.0f), 0, 0.0});
        queuedFrames_ += gap;
    }
    blocks_.push_back({std::vector<float>(interleaved, interleaved + frames * channels_), 0, 0.0});
    queuedFrames_ += frames;
    // Above it (PipeWire's clocks drift, or the delay shrank): drop the oldest samples.
    while (queuedFrames_ > keep + tolerance + frames && !blocks_.empty()) {
        Block& front = blocks_.front();
        const size_t available = (front.samples.size() - front.position) / channels_;
        const size_t drop = std::min(available, queuedFrames_ - keep);
        front.position += drop * channels_;
        queuedFrames_ -= drop;
        if (front.position >= front.samples.size()) blocks_.pop_front();
    }
}

uint64_t AudioOutput::flush()
{
    uint64_t g;
    {
        std::lock_guard lock(mutex_);
        blocks_.clear();
        queuedFrames_ = 0;
        clockValid_ = false;
        frozenValid_ = false;
        g = ++generation_;
    }
    space_.notify_all();
    return g;
}

uint64_t AudioOutput::generation() const
{
    std::lock_guard lock(mutex_);
    return generation_;
}

void AudioOutput::setPaused(bool paused)
{
    {
        std::lock_guard lock(mutex_);
        if (paused == paused_) return;
        if (paused) {
            frozenValid_ = clockValid_;
            if (clockValid_) {
                const double elapsed = std::chrono::duration<double>(Clock::now() - baseTime_).count();
                frozenPts_ = std::min(basePts_ + elapsed, limitPts_);
            }
        }
        paused_ = paused;
        clockValid_ = false; // re-established by the first callback after resume
    }
    std::lock_guard life(lifeMutex_);
    if (loop_ && stream_) {
        pw_thread_loop_lock(loop_);
        pw_stream_set_active(stream_, !paused);
        pw_thread_loop_unlock(loop_);
    }
}

void AudioOutput::setVolume(float volume)
{
    std::lock_guard lock(mutex_);
    volume_ = std::clamp(volume, 0.0f, 1.5f);
}

float AudioOutput::volume() const
{
    std::lock_guard lock(mutex_);
    return volume_;
}

std::optional<double> AudioOutput::clock(Clock::time_point now) const
{
    std::lock_guard lock(mutex_);
    if (paused_) return frozenValid_ ? std::optional<double>(frozenPts_) : std::nullopt;
    if (!clockValid_) return std::nullopt;
    const double elapsed = std::chrono::duration<double>(now - baseTime_).count();
    return std::min(basePts_ + std::max(0.0, elapsed), limitPts_);
}

void AudioOutput::setTap(AudioTap* tap)
{
    std::lock_guard lock(tapMutex_);
    tap_ = tap;
}

void AudioOutput::process()
{
    pw_buffer* b = pw_stream_dequeue_buffer(stream_);
    if (!b) return;
    spa_buffer* buf = b->buffer;
    auto* dst = static_cast<float*>(buf->datas[0].data);
    if (!dst) {
        buf->datas[0].chunk->offset = 0;
        buf->datas[0].chunk->size = 0;   // nothing written: no stale size back to the graph
        pw_stream_queue_buffer(stream_, b);
        return;
    }
    const uint32_t stride = sizeof(float) * channels_;
    uint32_t frames = buf->datas[0].maxsize / stride;
    if (b->requested) frames = std::min<uint32_t>(frames, uint32_t(b->requested));

    uint32_t written = 0;
    double startPts = 0;
    bool haveStart = false;
    double heardLatency = 0;
    std::unique_lock tapLock(tapMutex_);
    float* tapOut = nullptr;
    if (tap_) {
        if (tapScratch_.size() < size_t(frames) * channels_) tapScratch_.resize(size_t(frames) * channels_);
        tapOut = tapScratch_.data();
    } else {
        tapLock.unlock();
    }
    {
        std::lock_guard lock(mutex_);
        const float volume = volume_;
        while (written < frames && !blocks_.empty() && !paused_) {
            Block& block = blocks_.front();
            if (!haveStart) {
                startPts = block.pts + double(block.position / channels_) / rate_;
                haveStart = true;
            }
            const size_t available = (block.samples.size() - block.position) / channels_;
            const size_t take = std::min<size_t>(available, frames - written);
            const float* src = block.samples.data() + block.position;
            float* out = dst + size_t(written) * channels_;
            for (size_t i = 0; i < take * channels_; ++i) out[i] = src[i] * volume;
            if (tapOut) std::memcpy(tapOut + size_t(written) * channels_, src, take * channels_ * sizeof(float));
            block.position += take * channels_;
            written += uint32_t(take);
            queuedFrames_ -= take;
            if (block.position >= block.samples.size()) blocks_.pop_front();
        }
        if (written < frames) {
            std::memset(dst + size_t(written) * channels_, 0, size_t(frames - written) * stride);
            if (!paused_ && written == 0) ++underruns_;
        }
        if (haveStart) {
            pw_time time{};
            double latency = 0;
            if (pw_stream_get_time_n(stream_, &time, sizeof(time)) == 0 && time.rate.denom) {
                latency = double(time.delay) * time.rate.num / time.rate.denom + double(time.buffered) / rate_;
            }
            // `time.now` is CLOCK_MONOTONIC, the clock behind std::chrono::steady_clock on Linux.
            heardLatency = latency;
            basePts_ = startPts - latency;
            baseTime_ = time.now ? Clock::time_point(std::chrono::nanoseconds(time.now)) : Clock::now();
            limitPts_ = startPts + double(written) / rate_ - latency;
            clockValid_ = true;
        } else if (!paused_) {
            clockValid_ = clockValid_ && Clock::now() < baseTime_ + std::chrono::milliseconds(200);
        }
    }
    space_.notify_one();
    if (tapOut && written)
        tap_->pcm(tapOut, written, rate_, channels_,
            Clock::now() + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(heardLatency)));
    if (tapLock.owns_lock()) tapLock.unlock();
    buf->datas[0].chunk->offset = 0;
    buf->datas[0].chunk->stride = int32_t(stride);
    buf->datas[0].chunk->size = frames * stride;
    pw_stream_queue_buffer(stream_, b);
}

} // namespace veyra::lnx::media
