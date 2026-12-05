// SPDX-License-Identifier: GPL-3.0-only
#include "fg/FrameInterpolator.h"

#include "common/Log.h"

#include <cstdlib>
#include <cstring>
#include <format>

namespace veyra::lnx::fg {
namespace {

constexpr const char* kComponent = "fg";
constexpr VkDeviceSize kFlagsStride = 256;  // RifeShotChange writes 20 bytes; 256 meets any storage offset alignment

void bufferBarrier(VkCommandBuffer cmd)
{
    VkMemoryBarrier2 b{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    b.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    b.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
    b.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    b.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_READ_BIT |
                      VK_ACCESS_2_TRANSFER_WRITE_BIT;
    VkDependencyInfo d{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    d.memoryBarrierCount = 1;
    d.pMemoryBarriers = &b;
    vkCmdPipelineBarrier2(cmd, &d);
}

uint32_t bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

} // namespace

bool FrameInterpolator::initialize(gfx::VulkanContext& context, const std::string& shaderDir, const InterpolatorConfig& config,
    std::string& error)
{
    shutdown();
    context_ = &context;
    config_ = config;
    if (config.width < 16 || config.height < 16) { error = "picture too small for frame generation"; return false; }
    const uint32_t multiple = uint32_t(64.0f / config.scale);
    paddedW_ = (config.width + multiple - 1) / multiple * multiple;
    paddedH_ = (config.height + multiple - 1) / multiple * multiple;
    if (!net_.initialize(context, shaderDir, config.model, paddedH_, paddedW_, error, config.scale)) return false;
    const std::filesystem::path dir(shaderDir);
    if (!pack_.create(context, (dir / "RifeFramePack.spv").string(), error) ||
        !unpack_.create(context, (dir / "RifeFrameUnpack.spv").string(), error) ||
        !shot_.create(context, (dir / "RifeShotChange.spv").string(), error)) {
        shutdown();
        return false;
    }
    const VkDeviceSize planeBytes = VkDeviceSize(paddedW_) * paddedH_ * 4 * 3;
    const VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bool ok = true;
    for (uint32_t s = 0; s < kSlots && ok; ++s) ok = context.createBuffer(planeBytes, usage, false, planes_[s], "fg-planes");
    // work: two 128x72 luma pictures + 32 block errors (RifeShotChange.hlsl).
    ok = ok && context.createBuffer((2 * 128 * 72 + 32) * 4, usage, false, work_, "fg-shot-work") &&
         context.createBuffer(kFlagsStride * (kSlots + 1), usage, false, flags_, "fg-shot-flags");
    if (!ok) {
        error = "frame generation buffers";
        shutdown();
        return false;
    }
    // VEYRA_FG_BORDER=1 / 0 forces the edge repair on / off (A/B comparisons).
    const char* borderEnv = std::getenv("VEYRA_FG_BORDER");
    if (borderEnv && (borderEnv[0] == '0' || borderEnv[0] == '1')) config_.borderRepair = borderEnv[0] == '1';
    if (config_.borderRepair) {
        std::string borderError;
        if (!border_.initialize(context, shaderDir, config.width, config.height, paddedW_, paddedH_, kSlots, borderError))
            log::warn(kComponent, "edge repair off: " + borderError);
    }
    newest_ = -1;
    frames_ = pushes_ = 0;
    // Serials restart at 1: features from before must not match a new pair (the arena is new).
    featuresValid_ = false;
    std::fill(std::begin(serial_), std::end(serial_), 0);
    log::info(kComponent, std::format("{} ready for {}x{} (network {}x{})", net_.modelName(), config.width, config.height, paddedW_, paddedH_));
    return true;
}

void FrameInterpolator::shutdown()
{
    if (!context_) return;
    net_.shutdown();
    border_.shutdown();
    pack_.destroy();
    unpack_.destroy();
    shot_.destroy();
    for (auto& b : planes_) context_->destroyBuffer(b);
    context_->destroyBuffer(work_);
    context_->destroyBuffer(flags_);
    frames_ = 0;
    newest_ = -1;
}

int FrameInterpolator::push(const gfx::CommandFrame& frame, const gfx::Image& picture)
{
    if (!ready() || picture.width != config_.width || picture.height != config_.height) return -1;
    const int slot = int((uint32_t(newest_ + 1)) % kSlots);
    const VkBuffer planes = planes_[slot].buffer;
    if (pushes_ == 0) {
        // The "always cut" record that slotPicture() reads.
        vkCmdFillBuffer(frame.cmd, flags_.buffer, kFlagsStride * kSlots, kFlagsStride, 1);
    }
    const uint32_t c[4] = {config_.width, config_.height, paddedW_, paddedH_};
    const gfx::PassResource rp[] = {gfx::PassResource::srv(0, picture.view), gfx::PassResource::uavBuffer(0, planes)};
    if (!pack_.dispatch(frame, rp, c, sizeof(c), (paddedW_ + 15) / 16, (paddedH_ + 15) / 16)) return -1;
    bufferBarrier(frame.cmd);
    // Shot change between the previous push and this one: luma -> block matching -> median.
    // Threshold 0.07: continuous pairs stay below 0.043, cuts reach 0.12-0.13 (RifeShotChange.hlsl).
    const uint32_t luma = pushes_ & 1;
    const gfx::PassResource rs[] = {gfx::PassResource::uavBuffer(0, planes), gfx::PassResource::uavBuffer(1, work_.buffer),
        gfx::PassResource::uavBuffer(2, flags_.buffer, kFlagsStride * VkDeviceSize(slot), kFlagsStride)};
    for (uint32_t mode = 0; mode < 3; ++mode) {
        const uint32_t sc[8] = {config_.width, config_.height, paddedW_, paddedH_, mode, luma, frames_ > 0 ? 1u : 0u, bits(config_.cutThreshold)};
        if (!shot_.dispatch(frame, rs, sc, sizeof(sc), mode == 0 ? (128 * 72 + 255) / 256 : mode == 1 ? 32 : 1, 1, 1)) return -1;
        bufferBarrier(frame.cmd);
    }
    // Edge repair: the border motion against the picture pushed before (none after a reset).
    if (border_.ready() && !border_.recordSource(frame, planes, slot, frames_ > 0 ? newest_ : -1)) return -1;
    newest_ = slot;
    ++pushes_;
    serial_[slot] = pushes_;
    if (frames_ < 2) ++frames_;
    return slot;
}

bool FrameInterpolator::beginGenerate(const gfx::CommandFrame& frame, int earlier, int later, float t)
{
    if (!ready() || earlier < 0 || later < 0 || earlier >= int(kSlots) || later >= int(kSlots)) return false;
    VkCommandBuffer cmd = frame.cmd;
    // Network input [1, 7, H, W]: earlier planes, later planes, timestep plane.
    const VkDeviceSize planeBytes = VkDeviceSize(paddedW_) * paddedH_ * 4;
    const VkBufferCopy a{0, 0, planeBytes * 3}, b{0, planeBytes * 3, planeBytes * 3};
    vkCmdCopyBuffer(cmd, planes_[earlier].buffer, net_.inputBuffer(), 1, &a);
    vkCmdCopyBuffer(cmd, planes_[later].buffer, net_.inputBuffer(), 1, &b);
    vkCmdFillBuffer(cmd, net_.inputBuffer(), planeBytes * 6, planeBytes, bits(t));
    bufferBarrier(cmd);
    // The feature encoder only runs for pictures the previous run did not have.
    const uint64_t first = serial_[earlier], second = serial_[later];
    fg::EncoderReuse reuse = fg::EncoderReuse::None;
    if (featuresValid_ && first == featureEarlier_ && second == featureLater_) reuse = fg::EncoderReuse::Same;
    else if (featuresValid_ && first == featureLater_) reuse = fg::EncoderReuse::Shift;
    net_.setEncoderReuse(reuse);
    featuresValid_ = false;   // until finishGenerate: the run may be abandoned
    pendingEarlier_ = first;
    pendingLater_ = second;
    pendingEarlierSlot_ = earlier;
    pendingT_ = t;
    return true;
}

EncoderReuse FrameInterpolator::predictReuse(int earlier, int later) const
{
    if (earlier < 0 || later < 0 || earlier >= int(kSlots) || later >= int(kSlots) || !featuresValid_) return EncoderReuse::None;
    // A plan without reusable encoder steps runs them in full whatever the pair (RifeNet::record).
    if (!net_.encoderReusable()) return EncoderReuse::None;
    if (serial_[earlier] == featureEarlier_ && serial_[later] == featureLater_) return EncoderReuse::Same;
    return serial_[earlier] == featureLater_ ? EncoderReuse::Shift : EncoderReuse::None;
}

bool FrameInterpolator::unpack(const gfx::CommandFrame& frame, VkBuffer generated, int earlier, int slot, float t,
    VkDeviceSize flagsOffset, gfx::Image& output)
{
    if (earlier < 0 || earlier >= int(kSlots)) return false;
    if (output.width != config_.width || output.height != config_.height) return false;
    VkCommandBuffer cmd = frame.cmd;
    gfx::VulkanContext::transition(cmd, output, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    const uint32_t c[8] = {config_.width, config_.height, paddedW_, paddedH_, bits(t), earlier != slot ? 1u : 0u, 0, 0};
    const gfx::PassResource ru[] = {gfx::PassResource::uavBuffer(0, generated), gfx::PassResource::uavBuffer(1, planes_[slot].buffer),
        gfx::PassResource::uavBuffer(2, flags_.buffer, flagsOffset, kFlagsStride), gfx::PassResource::uav(3, output.view),
        gfx::PassResource::uavBuffer(4, planes_[earlier].buffer)};
    if (!unpack_.dispatch(frame, ru, c, sizeof(c), (config_.width + 15) / 16, (config_.height + 15) / 16)) return false;
    if (earlier != slot && border_.ready()) {
        bufferBarrier(cmd);   // the unpacked picture, read and written in place by the repair
        if (!border_.compose(frame, planes_[earlier].buffer, planes_[slot].buffer, earlier, slot, t, flags_.buffer, flagsOffset,
                kFlagsStride, output))
            return false;
    }
    gfx::VulkanContext::transition(cmd, output, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    return true;
}

bool FrameInterpolator::finishGenerate(const gfx::CommandFrame& frame, int later, gfx::Image& output)
{
    if (!ready() || later < 0 || later >= int(kSlots)) return false;
    featureEarlier_ = pendingEarlier_;
    featureLater_ = pendingLater_;
    featuresValid_ = true;
    return unpack(frame, net_.outputBuffer(), pendingEarlierSlot_, later, pendingT_, kFlagsStride * VkDeviceSize(later), output);
}

bool FrameInterpolator::recordJob(const gfx::CommandFrame& computeFrame, int earlier, int later, float t, VkBuffer result)
{
    if (!beginGenerate(computeFrame, earlier, later, t) || !net_.record(computeFrame)) return false;
    const VkBufferCopy copy{0, 0, outputBytes()};
    vkCmdCopyBuffer(computeFrame.cmd, net_.outputBuffer(), result, 1, &copy);
    featureEarlier_ = pendingEarlier_;
    featureLater_ = pendingLater_;
    featuresValid_ = true;
    return true;
}

bool FrameInterpolator::finishFrom(const gfx::CommandFrame& frame, int earlier, int later, float t, VkBuffer result, gfx::Image& output)
{
    if (!ready() || later < 0 || later >= int(kSlots)) return false;
    bufferBarrier(frame.cmd);
    return unpack(frame, result, earlier, later, t, kFlagsStride * VkDeviceSize(later), output);
}

bool FrameInterpolator::slotPicture(const gfx::CommandFrame& frame, int slot, gfx::Image& output)
{
    if (!ready() || slot < 0 || slot >= int(kSlots)) return false;
    return unpack(frame, planes_[slot].buffer, slot, slot, 1.0f, kFlagsStride * kSlots, output);
}

bool FrameInterpolator::generate(const gfx::CommandFrame& frame, float t, gfx::Image& output)
{
    if (!hasPair()) return false;
    const int later = newest_, earlier = int((uint32_t(newest_) + kSlots - 1) % kSlots);
    return beginGenerate(frame, earlier, later, t) && net_.record(frame) && finishGenerate(frame, later, output);
}

} // namespace veyra::lnx::fg
