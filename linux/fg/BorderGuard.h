#pragma once

// Screen-edge repair for generated pictures (the Windows BorderGuard, "画面边缘修补").
// Content that enters or leaves the screen exists in only one of the two source pictures,
// so the network has nothing to warp it from and smears the border. This estimates motion
// in the border strips only (its own small coarse-to-fine block matcher, per source picture
// against the one before it), then forward-splats the one-sided content to the generated
// time and writes it into the 4 border bands of the generated picture; the interior is never
// touched. Pictures come as FrameInterpolator's sRGB planes; per-slot flows follow the ring.

#include "gfx/ComputePass.h"
#include "gfx/VulkanContext.h"

#include <string>
#include <vector>

namespace veyra::lnx::fg {

class BorderGuard {
public:
    BorderGuard() = default;
    ~BorderGuard() { shutdown(); }
    BorderGuard(const BorderGuard&) = delete;
    BorderGuard& operator=(const BorderGuard&) = delete;

    // workW x workH: the picture; paddedW x paddedH: the planes' layout; one flow per slot.
    bool initialize(gfx::VulkanContext& context, const std::string& shaderDir, uint32_t workW, uint32_t workH,
        uint32_t paddedW, uint32_t paddedH, uint32_t slots, std::string& error);
    void shutdown();
    bool ready() const { return context_ != nullptr && !flow_.empty(); }

    // After `slot`'s planes were packed: its compact pictures, and its flow against `previous`
    // (the slot pushed before it, -1 after a reset: no flow).
    bool recordSource(const gfx::CommandFrame& frame, VkBuffer planes, int slot, int previous);
    // The generated picture between `earlier` and `later` at t, already in `output` (GENERAL,
    // written by a compute shader): its border bands repaired in place. `cutFlags`: the pair's
    // RifeShotChange record (a cut skips the repair).
    bool compose(const gfx::CommandFrame& frame, VkBuffer planesA, VkBuffer planesB, int earlier, int later, float t,
        VkBuffer cutFlags, VkDeviceSize cutOffset, VkDeviceSize cutRange, gfx::Image& output);

private:
    gfx::VulkanContext* context_ = nullptr;
    gfx::ComputePass luma_, flowPass_, edge_, splat_, resolve_;
    uint32_t workW_ = 0, workH_ = 0, paddedW_ = 0, paddedH_ = 0;
    uint32_t histW_ = 0, histH_ = 0, coarseW_ = 0, coarseH_ = 0, bandW_ = 0, bandH_ = 0, maxDim_ = 0;
    std::vector<gfx::Buffer> fast_, coarse_, flow_, edgeVel_;   // per slot
    std::vector<bool> valid_;                                    // per slot: flow_ holds a flow
    gfx::Buffer coarseFwd_, coarseBwd_, flowRaw_, edgeRaw_, splatBuf_;
};

} // namespace veyra::lnx::fg
