// SPDX-License-Identifier: GPL-3.0-only
#include "app/PresentReadback.h"

#include <algorithm>
#include <bit>
#include <filesystem>

namespace veyra::lnx::app {
namespace {
float bits(uint32_t v) { return std::bit_cast<float>(v); }
}

bool PresentReadback::create(gfx::VulkanContext& context, const std::string& shaderDir, std::string& error)
{
    context_ = &context;
    const auto path = [&](const char* n) { return (std::filesystem::path(shaderDir) / n).string(); };
    return scale_.create(context, path("ScaleBlit.spv"), error) && toNv12_.create(context, path("RgbToNv12.spv"), error);
}

void PresentReadback::destroy()
{
    if (!context_) return;
    context_->waitIdle();
    for (Slot& s : slots_) context_->destroyBuffer(s.buffer);
    slots_.clear();
    for (gfx::Image* i : {&scaled_, &yPlane_, &uvPlane_}) context_->destroyImage(*i);
    scale_.destroy();
    toNv12_.destroy();
    width_ = height_ = 0;
    context_ = nullptr;
}

void PresentReadback::reset()
{
    for (Slot& s : slots_) s.pending = false;
}

void PresentReadback::harvest(Slot& slot, const Sink& sink)
{
    if (!slot.pending) return;
    slot.pending = false;
    if (sink) sink(static_cast<const uint8_t*>(slot.buffer.mapped), slot.width, slot.height, slot.presented);
}

void PresentReadback::flush(const Sink& sink)
{
    if (!context_) return;
    context_->waitIdle();
    std::vector<Slot*> pending;
    for (Slot& s : slots_)
        if (s.pending) pending.push_back(&s);
    std::sort(pending.begin(), pending.end(), [](const Slot* a, const Slot* b) { return a->presented < b->presented; });
    for (Slot* s : pending) harvest(*s, sink); // oldest first: presentation order
}

bool PresentReadback::ensureTargets(uint32_t width, uint32_t height, const Sink& sink)
{
    const uint32_t slotCount = context_->commandSlotCount();
    if (width == width_ && height == height_ && slots_.size() == slotCount) return true;
    flush(sink); // frames converted at the old size go first
    for (Slot& s : slots_) context_->destroyBuffer(s.buffer);
    for (gfx::Image* i : {&scaled_, &yPlane_, &uvPlane_}) context_->destroyImage(*i);
    slots_.assign(slotCount, Slot{});
    width_ = height_ = 0;
    const VkImageUsageFlags usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    if (!context_->createImage2D(width, height, VK_FORMAT_R8_UNORM, usage, yPlane_, "readback-y") ||
        !context_->createImage2D(width / 2, height / 2, VK_FORMAT_R8G8_UNORM, usage, uvPlane_, "readback-uv"))
        return false;
    const VkDeviceSize bytes = VkDeviceSize(width) * height * 3 / 2;
    for (Slot& s : slots_)
        if (!context_->createBuffer(bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, s.buffer, "readback-nv12")) return false;
    width_ = width;
    height_ = height;
    return true;
}

bool PresentReadback::record(const gfx::CommandFrame& frame, gfx::Image& display, uint32_t w, uint32_t h, const Sink& sink)
{
    if (!context_ || w < 2 || h < 2 || (w & 1) || (h & 1)) return false;
    if (!ensureTargets(w, h, sink)) return false;
    if (frame.slot >= slots_.size()) return false;
    Slot& slot = slots_[frame.slot];
    // Qt waits for frame K-2 before it starts frame K and every Qt frame advances the slot, so
    // every slot but the previous frame's holds a finished conversion. Hand them all over now,
    // oldest first: harvesting only this frame's slot delivered pictures out of order when
    // frames without a readback (UI-only redraws, frame-generation work frames) came between.
    {
        const size_t previous = (frame.slot + slots_.size() - 1) % slots_.size();
        std::vector<Slot*> done;
        for (size_t i = 0; i < slots_.size(); ++i)
            if (i != previous && slots_[i].pending) done.push_back(&slots_[i]);
        std::sort(done.begin(), done.end(), [](const Slot* a, const Slot* b) { return a->presented < b->presented; });
        for (Slot* s : done) harvest(*s, sink);
    }
    VkCommandBuffer cmd = frame.cmd;

    gfx::Image* source = &display;
    uint32_t sourceW = display.width, sourceH = display.height;
    // Same size, or one row/column larger (odd window): converted 1:1, cropped.
    const bool direct = display.width >= w && display.height >= h && display.width - w <= 1 && display.height - h <= 1;
    if (!direct) {
        if (!scaled_.valid() || scaled_.width != w || scaled_.height != h) {
            context_->destroyImage(scaled_);
            if (!context_->createImage2D(w, h, VK_FORMAT_R8G8B8A8_UNORM,
                    VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, scaled_, "readback-scaled"))
                return false;
        }
        gfx::VulkanContext::transition(cmd, scaled_, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        // encodeSrgb = 0: the presented values are already encoded; plain bilinear scale.
        const float c[8] = {bits(display.width), bits(display.height), bits(w), bits(h), 0, 0, 0, 0};
        const gfx::PassResource r[] = {gfx::PassResource::srv(0, display.view), gfx::PassResource::uav(0, scaled_.view)};
        if (!scale_.dispatch(frame, r, c, sizeof(c), (w + 15) / 16, (h + 15) / 16)) return false;
        gfx::VulkanContext::transition(cmd, scaled_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        source = &scaled_;
        sourceW = w;
        sourceH = h;
    }
    for (gfx::Image* plane : {&yPlane_, &uvPlane_})
        gfx::VulkanContext::transition(cmd, *plane, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    // The presented picture is already dithered: no extra dither here.
    const float c[8] = {bits(w), bits(h), 0, 0, bits(sourceW), bits(sourceH), 0, 0};
    const gfx::PassResource r[] = {gfx::PassResource::srv(0, source->view), gfx::PassResource::uav(0, yPlane_.view),
        gfx::PassResource::uav(1, uvPlane_.view)};
    if (!toNv12_.dispatch(frame, r, c, sizeof(c), (w + 15) / 16, (h + 15) / 16)) return false;
    for (gfx::Image* plane : {&yPlane_, &uvPlane_})
        gfx::VulkanContext::transition(cmd, *plane, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_2_COPY_BIT,
            VK_ACCESS_2_TRANSFER_READ_BIT);
    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {w, h, 1};
    vkCmdCopyImageToBuffer(cmd, yPlane_.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, slot.buffer.buffer, 1, &region);
    region.bufferOffset = VkDeviceSize(w) * h;
    region.imageExtent = {w / 2, h / 2, 1};
    vkCmdCopyImageToBuffer(cmd, uvPlane_.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, slot.buffer.buffer, 1, &region);
    // Make the copy visible to host reads once the submission has completed.
    VkMemoryBarrier2 toHost{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    toHost.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
    toHost.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    toHost.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
    toHost.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &toHost;
    vkCmdPipelineBarrier2(cmd, &dep);
    slot.pending = true;
    slot.width = w;
    slot.height = h;
    slot.presented = Clock::now();
    return true;
}

} // namespace veyra::lnx::app
