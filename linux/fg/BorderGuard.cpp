// SPDX-License-Identifier: GPL-3.0-only
#include "fg/BorderGuard.h"

#include "common/Log.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <format>

namespace veyra::lnx::fg {
namespace {

constexpr const char* kComponent = "fg-border";

void barrier(VkCommandBuffer cmd)
{
    VkMemoryBarrier2 b{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    b.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    b.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
    b.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    b.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
    VkDependencyInfo d{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    d.memoryBarrierCount = 1;
    d.pMemoryBarriers = &b;
    vkCmdPipelineBarrier2(cmd, &d);
}

uint32_t bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
uint32_t groups(uint32_t n, uint32_t size) { return (n + size - 1) / size; }

} // namespace

bool BorderGuard::initialize(gfx::VulkanContext& context, const std::string& shaderDir, uint32_t workW, uint32_t workH,
    uint32_t paddedW, uint32_t paddedH, uint32_t slots, std::string& error)
{
    shutdown();
    if (workW < 64 || workH < 64) { error = "picture too small for edge repair"; return false; }
    context_ = &context;
    workW_ = workW;
    workH_ = workH;
    paddedW_ = paddedW;
    paddedH_ = paddedH;
    // As on Windows: matching at most 640x360 (half size or less), the coarse level 4x smaller;
    // bands of 8% of the size (at most 256 / 160 px).
    const double scale = std::min({0.5, 640.0 / double(workW), 360.0 / double(workH)});
    histW_ = std::max(64u, uint32_t(double(workW) * scale + 0.5) & ~3u);
    histH_ = std::max(64u, uint32_t(double(workH) * scale + 0.5) & ~3u);
    coarseW_ = std::max(32u, histW_ / 4u);
    coarseH_ = std::max(32u, histH_ / 4u);
    bandW_ = std::min({uint32_t(std::ceil(0.08 * workW)), 256u, workW / 2u});
    bandH_ = std::min({uint32_t(std::ceil(0.08 * workH)), 160u, workH / 2u});
    maxDim_ = std::max(workW, workH);

    const std::filesystem::path dir(shaderDir);
    if (!luma_.create(context, (dir / "FgBorderLuma.spv").string(), error) ||
        !flowPass_.create(context, (dir / "FgBorderFlow.spv").string(), error) ||
        !edge_.create(context, (dir / "FgBorderEdgeVel.spv").string(), error) ||
        !splat_.create(context, (dir / "FgBorderSplat.spv").string(), error) ||
        !resolve_.create(context, (dir / "FgBorderResolve.spv").string(), error)) {
        shutdown();
        return false;
    }
    const VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    const VkDeviceSize hist = VkDeviceSize(histW_) * histH_ * 16, coarse = VkDeviceSize(coarseW_) * coarseH_ * 16,
                       edges = VkDeviceSize(maxDim_) * 4 * 16;
    bool ok = true;
    fast_.resize(slots);
    coarse_.resize(slots);
    flow_.resize(slots);
    edgeVel_.resize(slots);
    valid_.assign(slots, false);
    for (uint32_t s = 0; s < slots && ok; ++s)
        ok = context.createBuffer(hist, usage, false, fast_[s], "fg-border-color") &&
             context.createBuffer(coarse, usage, false, coarse_[s], "fg-border-coarse") &&
             context.createBuffer(hist, usage, false, flow_[s], "fg-border-flow") &&
             context.createBuffer(edges, usage, false, edgeVel_[s], "fg-border-edges");
    ok = ok && context.createBuffer(coarse, usage, false, coarseFwd_, "fg-border-coarse-fwd") &&
         context.createBuffer(coarse, usage, false, coarseBwd_, "fg-border-coarse-bwd") &&
         context.createBuffer(hist, usage, false, flowRaw_, "fg-border-flow-raw") &&
         context.createBuffer(edges, usage, false, edgeRaw_, "fg-border-edges-raw") &&
         context.createBuffer(VkDeviceSize(workW) * workH * 4, usage, false, splatBuf_, "fg-border-splat");
    if (!ok) {
        error = "edge repair buffers";
        shutdown();
        return false;
    }
    log::info(kComponent, std::format("edge repair ready: matching {}x{} (coarse {}x{}), bands {}x{} px",
        histW_, histH_, coarseW_, coarseH_, bandW_, bandH_));
    return true;
}

void BorderGuard::shutdown()
{
    if (!context_) return;
    luma_.destroy();
    flowPass_.destroy();
    edge_.destroy();
    splat_.destroy();
    resolve_.destroy();
    for (auto* list : {&fast_, &coarse_, &flow_, &edgeVel_})
        for (auto& b : *list) context_->destroyBuffer(b);
    fast_.clear();
    coarse_.clear();
    flow_.clear();
    edgeVel_.clear();
    valid_.clear();
    for (auto* b : {&coarseFwd_, &coarseBwd_, &flowRaw_, &edgeRaw_, &splatBuf_}) context_->destroyBuffer(*b);
    context_ = nullptr;
}

bool BorderGuard::recordSource(const gfx::CommandFrame& frame, VkBuffer planes, int slot, int previous)
{
    if (!ready() || slot < 0 || size_t(slot) >= flow_.size()) return false;
    const VkCommandBuffer cmd = frame.cmd;
    // 1. The compact picture and its coarse level.
    {
        const uint32_t c[8] = {workW_, workH_, histW_, histH_, 0, paddedW_, paddedH_, 0};
        const gfx::PassResource r[] = {gfx::PassResource::uavBuffer(0, planes), gfx::PassResource::uavBuffer(2, fast_[slot].buffer)};
        if (!luma_.dispatch(frame, r, c, sizeof(c), groups(histW_, 16), groups(histH_, 16))) return false;
        barrier(cmd);
        const uint32_t c1[8] = {histW_, histH_, coarseW_, coarseH_, 1, paddedW_, paddedH_, 0};
        const gfx::PassResource r1[] = {gfx::PassResource::uavBuffer(1, fast_[slot].buffer), gfx::PassResource::uavBuffer(2, coarse_[slot].buffer)};
        if (!luma_.dispatch(frame, r1, c1, sizeof(c1), groups(coarseW_, 16), groups(coarseH_, 16))) return false;
        barrier(cmd);
    }
    valid_[slot] = false;
    if (previous < 0 || size_t(previous) >= flow_.size() || previous == slot) return true;
    // 2. Coarse B->A and A->B, 3. fine B->A with the forward-backward check, 4. median.
    const auto flowPass = [&](uint32_t mode, VkBuffer src, VkBuffer ref, VkBuffer a, VkBuffer b, VkBuffer out, uint32_t w, uint32_t h) {
        const uint32_t c[12] = {workW_, workH_, w, h, bandW_, bandH_, mode, coarseW_, coarseH_, 0, 0, 0};
        const gfx::PassResource r[] = {gfx::PassResource::uavBuffer(0, src), gfx::PassResource::uavBuffer(1, ref),
            gfx::PassResource::uavBuffer(2, a), gfx::PassResource::uavBuffer(3, b), gfx::PassResource::uavBuffer(4, out)};
        return flowPass_.dispatch(frame, r, c, sizeof(c), groups(w, 16), groups(h, 16));
    };
    const VkBuffer cur = coarse_[slot].buffer, prev = coarse_[previous].buffer;
    if (!flowPass(0, cur, prev, coarseFwd_.buffer, coarseBwd_.buffer, coarseFwd_.buffer, coarseW_, coarseH_) ||
        !flowPass(1, prev, cur, coarseFwd_.buffer, coarseBwd_.buffer, coarseBwd_.buffer, coarseW_, coarseH_))
        return false;
    barrier(cmd);
    if (!flowPass(2, fast_[slot].buffer, fast_[previous].buffer, coarseFwd_.buffer, coarseBwd_.buffer, flowRaw_.buffer, histW_, histH_))
        return false;
    barrier(cmd);
    if (!flowPass(3, fast_[slot].buffer, fast_[previous].buffer, flowRaw_.buffer, coarseBwd_.buffer, flow_[slot].buffer, histW_, histH_))
        return false;
    barrier(cmd);
    // 5. Velocity entering along each edge, then filled into empty rows / columns.
    const uint32_t e0[8] = {workW_, workH_, bandW_, bandH_, maxDim_, 0, histW_, histH_};
    const gfx::PassResource re0[] = {gfx::PassResource::uavBuffer(0, flow_[slot].buffer), gfx::PassResource::uavBuffer(1, edgeRaw_.buffer)};
    if (!edge_.dispatch(frame, re0, e0, sizeof(e0), groups(maxDim_, 64), 4)) return false;
    barrier(cmd);
    const uint32_t e1[8] = {workW_, workH_, bandW_, bandH_, maxDim_, 1, histW_, histH_};
    const gfx::PassResource re1[] = {gfx::PassResource::uavBuffer(0, edgeRaw_.buffer), gfx::PassResource::uavBuffer(1, edgeVel_[slot].buffer)};
    if (!edge_.dispatch(frame, re1, e1, sizeof(e1), groups(maxDim_, 64), 4)) return false;
    barrier(cmd);
    valid_[slot] = true;
    return true;
}

bool BorderGuard::compose(const gfx::CommandFrame& frame, VkBuffer planesA, VkBuffer planesB, int earlier, int later, float t,
    VkBuffer cutFlags, VkDeviceSize cutOffset, VkDeviceSize cutRange, gfx::Image& output)
{
    if (!ready() || earlier < 0 || later < 0 || size_t(earlier) >= flow_.size() || size_t(later) >= flow_.size()) return false;
    if (!valid_[later] || output.width != workW_ || output.height != workH_) return true;   // no flow for this pair
    const VkCommandBuffer cmd = frame.cmd;
    vkCmdFillBuffer(cmd, splatBuf_.buffer, 0, VK_WHOLE_SIZE, 0);
    barrier(cmd);
    // Splat from the 4 border strips (twice the band, at most 255 px deep: the packed depth).
    const uint32_t splatW = std::min({workW_ / 2u, 255u, bandW_ * 2u});
    const uint32_t splatH = std::min({workH_ / 2u, 255u, bandH_ * 2u});
    struct Band { uint32_t x, y, w, h, id; };
    const Band splatBands[4] = {{0, 0, splatW, workH_, 0}, {workW_ - splatW, 0, splatW, workH_, 1},
        {0, 0, workW_, splatH, 2}, {0, workH_ - splatH, workW_, splatH, 3}};
    const uint32_t flags = (valid_[earlier] ? 1u : 0u) | 2u;
    const gfx::PassResource rs[] = {gfx::PassResource::uavBuffer(0, flow_[later].buffer),
        gfx::PassResource::uavBuffer(1, flow_[earlier].buffer), gfx::PassResource::uavBuffer(2, edgeVel_[later].buffer),
        gfx::PassResource::uavBuffer(3, cutFlags, cutOffset, cutRange), gfx::PassResource::uavBuffer(4, splatBuf_.buffer)};
    for (const auto& b : splatBands) {
        const uint32_t c[16] = {workW_, workH_, b.x, b.y, b.w, b.h, b.id, bandW_, bandH_, flags, bits(t), histW_, histH_, maxDim_, 0, 0};
        if (!splat_.dispatch(frame, rs, c, sizeof(c), groups(b.w, 16), groups(b.h, 16))) return false;
    }
    barrier(cmd);
    // Resolve into the 4 disjoint bands of the generated picture.
    const uint32_t midW = workW_ > 2 * bandW_ ? workW_ - 2 * bandW_ : 0;
    const Band bands[4] = {{0, 0, bandW_, workH_, 0}, {workW_ - bandW_, 0, bandW_, workH_, 1},
        {bandW_, 0, midW, bandH_, 2}, {bandW_, workH_ - bandH_, midW, bandH_, 3}};
    const gfx::PassResource rr[] = {gfx::PassResource::uavBuffer(0, planesA), gfx::PassResource::uavBuffer(1, planesB),
        gfx::PassResource::uavBuffer(2, flow_[later].buffer), gfx::PassResource::uavBuffer(3, splatBuf_.buffer),
        gfx::PassResource::uavBuffer(4, cutFlags, cutOffset, cutRange), gfx::PassResource::uav(5, output.view)};
    for (const auto& b : bands) {
        if (!b.w || !b.h) continue;
        const uint32_t c[16] = {workW_, workH_, b.x, b.y, b.w, b.h, b.id, bandW_, bandH_, paddedW_, paddedH_, histW_, histH_, 0, 0, 0};
        if (!resolve_.dispatch(frame, rr, c, sizeof(c), groups(b.w, 16), groups(b.h, 16))) return false;
    }
    return true;
}

} // namespace veyra::lnx::fg
