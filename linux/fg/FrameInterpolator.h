#pragma once

// Frame generation on Linux: RIFE (fg/RifeVk) between two pictures of the
// effect chain. The Linux counterpart of RifeDmlBackend's capture / generate /
// copyOutput:
//   push()      packs the newest picture (linear RGBA16F) as sRGB planes and
//               runs the motion-compensated shot-change test of
//               shaders/RifeShotChange.hlsl against the previous one;
//   generate()  runs the network for the picture at t in (0, 1) between the
//               previous and the newest picture and writes it (linear) into a
//               caller image; across a cut it writes the newest picture.
// Everything is recorded into the caller's command buffer; no CPU waits.

#include "fg/RifeVk.h"
#include "gfx/ComputePass.h"
#include "gfx/VulkanContext.h"

#include <filesystem>
#include <string>

namespace veyra::lnx::fg {

struct InterpolatorConfig {
    std::filesystem::path model;   // rife_v4.26.onnx / rife_v4.22_lite.onnx (vs-mlrt v2 layout)
    uint32_t width = 0, height = 0; // picture size; the network runs at the next multiple of 64
    float cutThreshold = 0.07f;    // RifeShotChange median block error that counts as a cut
};

class FrameInterpolator {
public:
    FrameInterpolator() = default;
    ~FrameInterpolator() { shutdown(); }
    FrameInterpolator(const FrameInterpolator&) = delete;
    FrameInterpolator& operator=(const FrameInterpolator&) = delete;

    bool initialize(gfx::VulkanContext& context, const std::string& shaderDir, const InterpolatorConfig& config, std::string& error);
    void shutdown();
    bool ready() const { return net_.ready(); }
    uint32_t width() const { return config_.width; }
    uint32_t height() const { return config_.height; }
    const std::string& modelName() const { return net_.modelName(); }
    RifeNet& network() { return net_; }

    // `frame`: config size, SHADER_READ_ONLY_OPTIMAL (left so).
    bool push(const gfx::CommandFrame& frame, const gfx::Image& picture);
    // A pair is available once two pictures were pushed since the last reset().
    bool hasPair() const { return frames_ >= 2; }
    // `output`: RGBA16F storage image of the config size; left SHADER_READ_ONLY_OPTIMAL.
    bool generate(const gfx::CommandFrame& frame, float t, gfx::Image& output);
    // Seek / new stream / size change: the next push starts a new pair.
    void reset() { frames_ = 0; }

private:
    gfx::VulkanContext* context_ = nullptr;
    InterpolatorConfig config_;
    RifeNet net_;
    gfx::ComputePass pack_, unpack_, shot_;
    gfx::Buffer planes_[2];        // sRGB planes [3, pH, pW] of the last two pictures
    gfx::Buffer work_, flags_;     // shot-change luma pictures / block errors, and its flags
    uint32_t paddedW_ = 0, paddedH_ = 0;
    uint32_t newest_ = 1;          // planes_ index of the newest picture
    uint32_t frames_ = 0;          // pictures pushed since reset (saturates at 2)
};

} // namespace veyra::lnx::fg
