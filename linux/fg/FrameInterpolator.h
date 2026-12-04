#pragma once

// Frame generation on Linux: RIFE (fg/RifeVk) between two pictures of the
// effect chain. The Linux counterpart of RifeDmlBackend's capture / generate /
// copyOutput:
//   push()      packs a picture (linear RGBA16F) as sRGB planes into the next
//               of kSlots ring slots and runs the motion-compensated
//               shot-change test of shaders/RifeShotChange.hlsl against the
//               picture pushed before it;
//   generate()  runs the network for the picture at t in (0, 1) between two
//               consecutive slots and writes it (linear) into a caller image;
//               across a cut it writes the later picture instead.
// Playback spreads one generation over several frames: beginGenerate(), then
// network().recordSteps() in pieces, then finishGenerate(). Only one
// generation is in progress at a time (the network has one arena).
// Everything is recorded into the caller's command buffers; no CPU waits.

#include "fg/BorderGuard.h"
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
    float scale = 1.0f;            // flow scale (1, 0.5, 0.25): the network runs at multiples of 64 / scale
    bool borderRepair = false;     // fg/BorderGuard: content entering / leaving at the screen edges
};

class FrameInterpolator {
public:
    static constexpr uint32_t kSlots = 6;

    FrameInterpolator() = default;
    ~FrameInterpolator() { shutdown(); }
    FrameInterpolator(const FrameInterpolator&) = delete;
    FrameInterpolator& operator=(const FrameInterpolator&) = delete;

    bool initialize(gfx::VulkanContext& context, const std::string& shaderDir, const InterpolatorConfig& config, std::string& error);
    void shutdown();
    bool ready() const { return net_.ready(); }
    bool borderRepair() const { return border_.ready(); }
    uint32_t width() const { return config_.width; }
    float scale() const { return config_.scale; }
    uint32_t height() const { return config_.height; }
    const std::string& modelName() const { return net_.modelName(); }
    RifeNet& network() { return net_; }

    // `picture`: config size, SHADER_READ_ONLY_OPTIMAL (left so). Returns the slot it went
    // to (the ring index after the previous push), or -1 on failure.
    int push(const gfx::CommandFrame& frame, const gfx::Image& picture);
    // The slot the next push() overwrites.
    int nextSlot() const { return int(uint32_t(newest_ + 1) % kSlots); }
    // Export: a pair exists once two pictures were pushed since the last reset().
    bool hasPair() const { return frames_ >= 2; }
    // Export: the picture at t between the last two pushes, in one go.
    bool generate(const gfx::CommandFrame& frame, float t, gfx::Image& output);

    // Playback: network input for (earlier slot, later slot) at t ...
    bool beginGenerate(const gfx::CommandFrame& frame, int earlier, int later, float t);
    // ... the network steps (network().recordSteps) ... then the result into `output`
    // (RGBA16F storage image, config size; left SHADER_READ_ONLY_OPTIMAL). `later` decides
    // the cut test: across a cut the output is the later picture.
    bool finishGenerate(const gfx::CommandFrame& frame, int later, gfx::Image& output);
    // Async compute: the whole run for (earlier, later, t) into an async frame, ending with a copy
    // of the network output into `result` (outputBytes()). Runs complete once submitted, so the
    // next run may reuse their encoder features.
    bool recordJob(const gfx::CommandFrame& computeFrame, int earlier, int later, float t, VkBuffer result);
    // Then, on the graphics queue once that submission completed: `result` into `output`.
    bool finishFrom(const gfx::CommandFrame& frame, int earlier, int later, float t, VkBuffer result, gfx::Image& output);
    VkDeviceSize outputBytes() const { return VkDeviceSize(paddedW_) * paddedH_ * 3 * 4; }
    // The picture of a slot itself, through the same conversion (shown real frames).
    bool slotPicture(const gfx::CommandFrame& frame, int slot, gfx::Image& output);

    // Seek / new stream / size change: the next push starts a new pair (no cut test).
    void reset() { frames_ = 0; abandon(); }
    // A generation begun but not finished (its network steps were not all recorded): the
    // next one cannot reuse the encoder features.
    void abandon() { featuresValid_ = false; }
    // The encoder reuse beginGenerate() would choose for this pair now.
    fg::EncoderReuse predictReuse(int earlier, int later) const;

private:
    // `earlier` / `t`: static pixels blend the two source pictures (see RifeFrameUnpack.hlsl);
    // earlier == slot with t = 1 shows the slot's picture.
    bool unpack(const gfx::CommandFrame& frame, VkBuffer generated, int earlier, int slot, float t, VkDeviceSize flagsOffset,
        gfx::Image& output);

    gfx::VulkanContext* context_ = nullptr;
    InterpolatorConfig config_;
    RifeNet net_;
    BorderGuard border_;
    gfx::ComputePass pack_, unpack_, shot_;
    gfx::Buffer planes_[kSlots];   // sRGB planes [3, pH, pW] per slot
    gfx::Buffer work_;             // shot-change luma pictures (2) + block errors
    gfx::Buffer flags_;            // per slot: RifeShotChange flags of (previous push, this slot); then one "always cut" record
    uint32_t paddedW_ = 0, paddedH_ = 0;
    int newest_ = -1;              // slot of the last push
    uint32_t frames_ = 0;          // pushes since reset (saturates at 2)
    uint32_t pushes_ = 0;          // alternates the shot-change luma picture
    // Encoder reuse: the pictures (push serials) the network's features belong to.
    uint64_t serial_[kSlots] = {};
    uint64_t featureEarlier_ = 0, featureLater_ = 0, pendingEarlier_ = 0, pendingLater_ = 0;
    int pendingEarlierSlot_ = -1;   // the running job's earlier slot and timestep (finishGenerate)
    float pendingT_ = 0.5f;
    bool featuresValid_ = false;
};

} // namespace veyra::lnx::fg
