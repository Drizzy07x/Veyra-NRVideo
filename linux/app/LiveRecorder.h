#pragma once

// Live recording of what the player presents (the Linux counterpart of the
// Windows engine/LiveRecorder): the processed picture at the size it is shown,
// with the sound PipeWire plays.
//
// Picture: record() runs inside the frame's command buffer. One RgbToNv12
// compute pass converts the presented RGBA8 image and copies the planes into
// that command slot's host buffer. The buffer is read when the slot comes
// round again (the GPU has finished it by then, the same ring guarantee the
// upload buffers rely on), so the render thread never waits for the GPU or the
// encoder. Readback exists only while recording is on - the explicitly
// enabled output boundary, like the Windows Media Foundation path. A frame
// that finds the encoder queue full is skipped and counted.
// Timestamps: when the frame was presented (variable frame rate), like Windows.
// Sound: the PCM before volume/mute with the moment it reaches the speaker
// (media::AudioTap); gaps become silence, overlaps are dropped, so the AAC
// 48 kHz stereo track stays continuous and on the picture's clock.
// File: fragmented MP4 (a crash keeps what was written). A change of the
// presented size continues in a new file (-2, -3, ...). Encoding and writing
// happen on the recorder's own thread; every queue is bounded.

#include "app/PresentReadback.h"
#include "media/AudioOutput.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace veyra::lnx::app {

struct RecordingOptions {
    std::string directory;     // created when missing
    std::string encoder;       // empty: av1_vaapi (16-aligned sizes), libsvtav1, libopenh264, libvpx-vp9
    int quality = -1;          // CRF / QP; -1: per-encoder default
    bool audio = true;
};

struct RecordingStatus {
    bool active = false;       // recording (or waiting for the first frame)
    bool finishing = false;    // a file is still being finished
    bool failed = false;       // the last recording stopped on an error
    std::string path;          // file being written, or the last one
    std::string error;
    std::string encoder;
    uint64_t frames = 0;       // frames encoded since start
    uint64_t dropped = 0;      // presented frames skipped (encoder or disk behind)
    double seconds = 0;        // since the first recorded frame
    uint32_t files = 0;
};

class LiveRecorder final : public media::AudioTap {
public:
    LiveRecorder() = default;
    ~LiveRecorder() override;
    LiveRecorder(const LiveRecorder&) = delete;
    LiveRecorder& operator=(const LiveRecorder&) = delete;

    bool create(gfx::VulkanContext& context, const std::string& shaderDir, std::string& error);
    void destroy(); // stops and waits for the file to be finished

    bool start(const RecordingOptions& options, std::string& error);
    // Stops taking frames; the file is finished on the recorder thread.
    void stop();
    bool active() const { return armed_.load(); }
    RecordingStatus status() const;

    // In the frame's command buffer. `display` is the presented RGBA8 image
    // (sRGB-encoded) in SHADER_READ_ONLY_OPTIMAL and stays there.
    void record(const gfx::CommandFrame& frame, gfx::Image& display);

    void pcm(const float* interleaved, size_t frames, uint32_t rate, uint32_t channels,
        std::chrono::steady_clock::time_point heard) override;

private:
    using Clock = std::chrono::steady_clock;
    struct VideoFrame {
        std::vector<uint8_t> nv12;
        uint32_t width = 0, height = 0;
        Clock::time_point presented;
    };
    struct AudioBlock {
        std::vector<float> samples; // interleaved
        uint32_t rate = 0, channels = 0;
        Clock::time_point heard;
    };
    // Hands one converted frame to the encoder queue (or counts it as skipped).
    void enqueue(const uint8_t* nv12, uint32_t width, uint32_t height, Clock::time_point presented);
    void worker(RecordingOptions options);
    void setError(const std::string& error);

    PresentReadback readback_;
    PresentReadback::Sink sink_;
    bool ready_ = false;

    std::atomic<bool> armed_{false};
    std::thread thread_;
    mutable std::mutex mutex_;
    std::condition_variable wake_;
    bool stopping_ = false;
    std::deque<VideoFrame> video_;
    std::deque<AudioBlock> audio_;
    size_t audioFrames_ = 0;
    std::vector<std::vector<uint8_t>> spare_; // recycled frame buffers
    RecordingStatus status_;
    Clock::time_point firstFrame_{};
};

} // namespace veyra::lnx::app
