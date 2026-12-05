#pragma once

// Virtual camera on Linux: the presented picture written to a v4l2loopback
// device (the module OBS and most Linux virtual cameras use), so browsers,
// video-call apps and OBS see it as a webcam. The counterpart of the Windows
// Media Foundation virtual camera; like there, it only runs while turned on
// (GPU NV12 conversion + bounded readback through PresentReadback) and the
// render thread never waits for the consumer.
//
// Output: NV12, fixed height (default 1080) with the picture's aspect, at the
// nominal rate given (frames are written as they are presented; the newest
// frame wins when the writer is behind). Audio is not part of it (Windows
// keeps the camera audio separate too).
//
// Needs the v4l2loopback kernel module loaded by the user, e.g.
//   sudo modprobe v4l2loopback video_nr=10 card_label="Veyra Virtual Camera" exclusive_caps=1

#include "app/PresentReadback.h"

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace veyra::lnx::app {

struct LoopbackDevice {
    std::string path;
    std::string card;
};
// /dev/video* whose driver is v4l2 loopback (VIDIOC_QUERYCAP only).
std::vector<LoopbackDevice> listLoopbackDevices();

struct VirtualCameraOptions {
    std::string device;        // empty: first v4l2loopback device
    uint32_t height = 1080;    // output height; width follows the picture aspect (even)
    uint32_t fps = 60;         // nominal rate announced to consumers
};

struct VirtualCameraStatus {
    bool active = false;
    bool failed = false;
    std::string device, error;
    uint32_t width = 0, height = 0;
    uint64_t frames = 0, dropped = 0;
};

class VirtualCameraOutput {
public:
    VirtualCameraOutput() = default;
    ~VirtualCameraOutput() { destroy(); }
    VirtualCameraOutput(const VirtualCameraOutput&) = delete;
    VirtualCameraOutput& operator=(const VirtualCameraOutput&) = delete;

    bool create(gfx::VulkanContext& context, const std::string& shaderDir, std::string& error);
    void destroy();
    bool start(const VirtualCameraOptions& options, std::string& error);
    void stop();
    bool active() const { return armed_.load(); }
    VirtualCameraStatus status() const;

    // In the frame's command buffer; `display` stays SHADER_READ_ONLY_OPTIMAL.
    void record(const gfx::CommandFrame& frame, gfx::Image& display);

private:
    void enqueue(const uint8_t* nv12, uint32_t width, uint32_t height);
    void writer();
    bool configure(uint32_t width, uint32_t height, std::string& error);
    void fail(const std::string& error);

    PresentReadback readback_;
    PresentReadback::Sink sink_;
    bool ready_ = false;
    VirtualCameraOptions options_;
    std::atomic<bool> armed_{false};
    std::thread thread_;
    mutable std::mutex mutex_;
    std::condition_variable wake_;
    bool stopping_ = false;
    std::vector<uint8_t> latest_;          // newest frame waiting for the writer
    uint32_t latestW_ = 0, latestH_ = 0;
    bool haveLatest_ = false;
    std::vector<uint8_t> writing_;
    int fd_ = -1;
    uint32_t fdW_ = 0, fdH_ = 0;
    // Output width chosen from the display's aspect on the first frame and kept: a streaming
    // v4l2loopback device keeps its format, so a window resize (width +-2) must not change it.
    uint32_t outW_ = 0;
    VirtualCameraStatus status_;
};

} // namespace veyra::lnx::app
