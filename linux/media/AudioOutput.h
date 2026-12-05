#pragma once

// PipeWire playback stream with a bounded sample queue and a media clock.
//
// The decode thread writes timestamped float chunks (write() blocks while the
// queue holds kQueueSeconds). PipeWire's process callback drains it on its
// realtime thread and records, from pw_stream_get_time_n(), which media time
// is reaching the speaker: pts of the samples written minus the graph delay
// and the stream's resampler backlog. clock() interpolates from that point
// with the monotonic clock, so the video can follow the audio (master clock).

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

struct pw_thread_loop;
struct pw_stream;

namespace veyra::lnx::media {

// Receives the PCM PipeWire takes from the stream, before volume and mute
// (the Windows RecordingAudioTap rule), with the moment it reaches the
// speaker. Called on PipeWire's thread: implementations copy and return.
class AudioTap {
public:
    virtual ~AudioTap() = default;
    virtual void pcm(const float* interleaved, size_t frames, uint32_t rate, uint32_t channels,
        std::chrono::steady_clock::time_point heard) = 0;
};

class AudioOutput {
public:
    using Clock = std::chrono::steady_clock;
    static constexpr double kQueueSeconds = 0.35;

    AudioOutput() = default;
    ~AudioOutput();
    AudioOutput(const AudioOutput&) = delete;
    AudioOutput& operator=(const AudioOutput&) = delete;

    // latencyFrames: the graph quantum asked for (0: ~20 ms; live sound asks for less).
    bool open(uint32_t rate, uint32_t channels, const std::string& mediaName, std::string& error, uint32_t latencyFrames = 0);
    void close();
    bool isOpen() const { return stream_ != nullptr; }
    // Reopens the stream after PipeWire went away (the daemon restarted, e.g. when a capture card
    // vanished under it), at most once a second. Call from the thread that writes or pushes.
    void maintain();

    // Blocks while the queue is full. Returns false when `generation` is no
    // longer current (a flush happened) or the output is closing.
    bool write(std::vector<float> samples, double pts, uint64_t generation);
    // Live sound (CaptureAudio, on its PipeWire thread): never blocks. Keeps about `keepSeconds`
    // queued: older samples are dropped above it and silence is added below it (each beyond
    // 10 ms of tolerance), so the sound follows a delayed picture.
    void pushLive(const float* interleaved, size_t frames, double keepSeconds);
    // Drops everything queued; writes must then carry the returned generation.
    uint64_t flush();
    uint64_t generation() const;
    void setPaused(bool paused);
    void setVolume(float volume); // 0..1.5, applied in the callback
    float volume() const;

    // Media time heard now; empty while unknown (nothing played since the
    // last flush/resume, or the queue ran dry).
    std::optional<double> clock(Clock::time_point now) const;

    // nullptr detaches; returns once no callback uses the previous tap.
    void setTap(AudioTap* tap);

    // Realtime callback (public for the C trampoline).
    void process();

private:
    struct Block {
        std::vector<float> samples;
        size_t position = 0; // in floats
        double pts = 0;
    };

    bool openLocked(uint32_t rate, uint32_t channels, const std::string& mediaName, std::string& error, uint32_t latencyFrames);
    void closeLocked();

    std::mutex lifeMutex_;            // open/close/reopen against setPaused
    std::string mediaName_;
    uint32_t latencyFrames_ = 0;
    bool wanted_ = false;             // opened by the owner (kept across failed reopens)
    std::chrono::steady_clock::time_point lastReopen_{};
    // Reopens that ended in an error before the stream ran: the retry interval doubles with
    // each (1 s up to 32 s), so a stream that fails for another reason (a format the graph
    // refuses) does not rebuild itself every second forever. Reset once it streams.
    uint32_t failedReopens_ = 0;

public:
    std::atomic<bool> lost_{false};      // set from PipeWire's thread (public for the C callback)
    std::atomic<bool> streamed_{false};  // reached STREAMING since the last (re)open

private:
    pw_thread_loop* loop_ = nullptr;
    pw_stream* stream_ = nullptr;
    void* listener_ = nullptr; // spa_hook storage
    uint32_t rate_ = 0, channels_ = 0;

    mutable std::mutex mutex_;
    std::condition_variable space_;
    std::deque<Block> blocks_;
    size_t queuedFrames_ = 0;
    uint64_t generation_ = 0;
    bool closing_ = false;
    bool paused_ = false;
    float volume_ = 1.0f;

    // Clock state (written by the callback, read by the render thread).
    bool clockValid_ = false;
    double basePts_ = 0;              // media time heard at baseTime_
    Clock::time_point baseTime_{};
    double limitPts_ = 0;             // end of what has been handed to PipeWire, minus latency
    double frozenPts_ = 0;            // while paused
    bool frozenValid_ = false;
    uint64_t underruns_ = 0;

    std::mutex tapMutex_;
    AudioTap* tap_ = nullptr;
    std::vector<float> tapScratch_;
};

} // namespace veyra::lnx::media
