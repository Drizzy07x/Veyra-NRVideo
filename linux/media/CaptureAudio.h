#pragma once

// Sound of a capture device. A USB capture card exposes its HDMI audio as a separate sound
// card on the same USB device; this finds that card's PipeWire source (through sysfs: the
// video node's USB device -> its sound card -> the source with that api.alsa.card) and
// forwards it to an AudioOutput with a small, adjustable queue (setDelay: keep the sound in
// step with a picture shown later, e.g. behind frame generation). When the card drops off the
// bus and comes back, a maintenance thread connects to its new source (and reopens the
// AudioOutput when PipeWire itself restarted), off the video decode thread: a reconnect waits
// on PipeWire round trips that can take seconds while it restarts.

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>

struct pw_thread_loop;
struct pw_stream;

namespace veyra::lnx::media {

class AudioOutput;

class CaptureAudio {
public:
    static constexpr uint32_t kRate = 48000, kChannels = 2;

    CaptureAudio() = default;
    ~CaptureAudio();
    CaptureAudio(const CaptureAudio&) = delete;
    CaptureAudio& operator=(const CaptureAudio&) = delete;

    // `videoDevice`: the capture spec (/dev/videoN[?...] or v4l2://...). False with an empty
    // error when the device has no sound card of its own.
    bool open(const std::string& videoDevice, AudioOutput& output, std::string& error);
    void close();
    // Opened (and not closed): the sound is forwarded, or will be again once it reconnects.
    bool isOpen() const { return wanted_.load(std::memory_order_relaxed); }
    // Sound queued before it plays, seconds (the picture's delay behind the capture).
    void setDelay(double seconds) { delay_.store(seconds, std::memory_order_relaxed); }
    std::string description() const;

    void process();   // realtime callback (public for the C trampoline)

private:
    bool connect(std::string& error);
    void disconnect();
    // Reconnect when no sound arrived for a second (the card was reset or re-plugged; its source
    // node is new). Rate-limited; runs on maintainer_.
    void maintain();
    void maintainLoop();

    std::thread maintainer_;
    std::mutex maintainMutex_;
    std::condition_variable maintainWake_;
    bool maintainStop_ = false;

    std::string device_;
    std::atomic<bool> wanted_{false};
    std::atomic<int64_t> lastData_{0};   // steady_clock ticks of the last sound received
    std::chrono::steady_clock::time_point lastAttempt_{};
    bool lostLogged_ = false;
    mutable std::mutex descriptionMutex_;
    pw_thread_loop* loop_ = nullptr;
    pw_stream* stream_ = nullptr;
    void* listener_ = nullptr;   // spa_hook storage
    AudioOutput* output_ = nullptr;
    std::atomic<double> delay_{0.0};
    std::string description_;
};

} // namespace veyra::lnx::media
