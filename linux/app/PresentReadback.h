#pragma once

// Presented picture -> NV12 in host memory, for the outputs that need the
// pixels on the CPU (live recording, virtual camera). Only runs while such an
// output is on.
//
// record() is called inside the frame's command buffer: an optional ScaleBlit
// to the output size, one RgbToNv12 pass, and a copy into the command slot's
// host buffer. The buffer is handed to the sink when the slot comes round
// again - the GPU has finished it by then (the ring guarantee the upload
// buffers rely on) - so the render thread never waits for the GPU. flush()
// waits for the device once and hands over what is still pending.

#include "gfx/ComputePass.h"
#include "gfx/VulkanContext.h"

#include <chrono>
#include <functional>
#include <vector>

namespace veyra::lnx::app {

class PresentReadback {
public:
    using Clock = std::chrono::steady_clock;
    // Tightly packed NV12 (w*h luma, then w*h/2 interleaved chroma), BT.709 limited.
    using Sink = std::function<void(const uint8_t* nv12, uint32_t width, uint32_t height, Clock::time_point presented)>;

    PresentReadback() = default;
    ~PresentReadback() { destroy(); }
    PresentReadback(const PresentReadback&) = delete;
    PresentReadback& operator=(const PresentReadback&) = delete;

    bool create(gfx::VulkanContext& context, const std::string& shaderDir, std::string& error);
    void destroy();

    // `display`: presented RGBA8 (sRGB-encoded) in SHADER_READ_ONLY_OPTIMAL; stays there.
    // `width/height` (even): output size; the picture is scaled to it when it differs.
    bool record(const gfx::CommandFrame& frame, gfx::Image& display, uint32_t width, uint32_t height, const Sink& sink);
    void flush(const Sink& sink);
    // Drops pending conversions (output turned off without wanting them).
    void reset();

private:
    struct Slot {
        gfx::Buffer buffer;
        bool pending = false;
        uint32_t width = 0, height = 0;
        Clock::time_point presented;
    };
    bool ensureTargets(uint32_t width, uint32_t height, const Sink& sink);
    void harvest(Slot& slot, const Sink& sink);

    gfx::VulkanContext* context_ = nullptr;
    gfx::ComputePass scale_, toNv12_;
    gfx::Image scaled_, yPlane_, uvPlane_;
    std::vector<Slot> slots_;
    uint32_t width_ = 0, height_ = 0;
};

} // namespace veyra::lnx::app
