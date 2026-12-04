#pragma once

// Sound of a capture device. A USB capture card exposes its HDMI audio as a separate sound
// card on the same USB device; this finds that card's PipeWire source (through sysfs: the
// video node's USB device -> its sound card -> the source with that api.alsa.card) and
// forwards it to an AudioOutput with a small, adjustable queue (setDelay: keep the sound in
// step with a picture shown later, e.g. behind frame generation).

#include <atomic>
#include <cstdint>
#include <string>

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
    bool isOpen() const { return stream_ != nullptr; }
    // Sound queued before it plays, seconds (the picture's delay behind the capture).
    void setDelay(double seconds) { delay_.store(seconds, std::memory_order_relaxed); }
    const std::string& description() const { return description_; }

    void process();   // realtime callback (public for the C trampoline)

private:
    pw_thread_loop* loop_ = nullptr;
    pw_stream* stream_ = nullptr;
    void* listener_ = nullptr;   // spa_hook storage
    AudioOutput* output_ = nullptr;
    std::atomic<double> delay_{0.0};
    std::string description_;
};

} // namespace veyra::lnx::media
