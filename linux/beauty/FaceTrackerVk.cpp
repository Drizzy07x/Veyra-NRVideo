// SPDX-License-Identifier: GPL-3.0-or-later
// Port of src/beauty/FaceTracker.cpp (same constants and tuning); keep in sync.
#include "beauty/FaceTrackerVk.h"

#include "beauty/ModelPaths.h"
#include "common/Log.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <format>

namespace veyra::lnx::beauty {
namespace {
constexpr uint32_t kTrackConstants = 16;
constexpr uint64_t kFaceBytes = 64;
uint32_t bitsOf(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

void barrier(VkCommandBuffer cmd, VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess)
{
    VkMemoryBarrier2 b{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    b.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    b.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
    b.dstStageMask = dstStage;
    b.dstAccessMask = dstAccess;
    VkDependencyInfo d{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    d.memoryBarrierCount = 1;
    d.pMemoryBarriers = &b;
    vkCmdPipelineBarrier2(cmd, &d);
}
void computeBarrier(VkCommandBuffer cmd)
{
    barrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
        VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT);
}
} // namespace

bool FaceTrackerVk::initialize(gfx::VulkanContext& context, const std::string& shaderDir, const std::filesystem::path& model,
    std::string& error)
{
    shutdown();
    context_ = &context;
    if (model.empty()) {
        error = "face model file not found";
        return false;
    }
    const uint32_t slots = context.commandSlotCount();
    YuNetConfig config;
    config.ringSlots = slots;
    config.readback = false; // the tracking pass consumes the candidates on the GPU
    config.scoreThreshold = keepThreshold_;
    if (!detector_.initialize(context, shaderDir, model, config, error)) return false;
    const VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (!track_.create(context, (std::filesystem::path(shaderDir) / "BeautyTrack.spv").string(), error) ||
        !context.createBuffer(kFaceEntries * kFaceBytes, usage, false, faces_, "beauty-faces") ||
        !context.createBuffer(FaceMeshVk::kShapeBytes, usage, false, shapes_, "beauty-shapes")) {
        if (error.empty()) error = "face tracker buffers";
        shutdown();
        return false;
    }
    for (uint32_t s = 0; s < slots; ++s) {
        gfx::Buffer r;
        if (!context.createBuffer(kFaceBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, r, "beauty-status")) {
            error = "face status readback";
            shutdown();
            return false;
        }
        readbacks_.push_back(r);
    }
    pending_.assign(slots, false);
    slots_ = slots;
    ready_ = true;
    // The face mesh is optional: without it every face keeps the oval from its box.
    std::string meshError;
    meshReady_ = mesh_.initialize(context, shaderDir, locateFaceMeshModel(), faces_.buffer, shapes_.buffer, meshError);
    if (!meshReady_) log::warn("beauty-mesh", "face mesh unavailable (" + meshError + "); faces keep the oval from their box");
    log::info("beauty-detect", std::format("face tracker ready: {}; model {}; slots {}", detector_.modelDescription(),
        model.filename().string(), slots));
    return true;
}

void FaceTrackerVk::shutdown()
{
    mesh_.shutdown();
    detector_.shutdown();
    if (context_) {
        context_->waitIdle();
        track_.destroy();
        context_->destroyBuffer(faces_);
        context_->destroyBuffer(shapes_);
        for (auto& r : readbacks_) context_->destroyBuffer(r);
    }
    readbacks_.clear();
    pending_.clear();
    slots_ = 0;
    ready_ = haveFrame_ = meshReady_ = meshCleared_ = buffersCleared_ = false;
    lastFrameId_ = detections_ = 0;
    lastPts_ = 0.0;
    faceCount_ = 0;
}

void FaceTrackerVk::configure(const veyra::engine::BeautyDetection& detection, float minConfidence)
{
    detection_ = detection;
    threshold_ = std::clamp(minConfidence, 0.3f, 0.95f);
    keepThreshold_ = std::max(0.3f, threshold_ - 0.15f); // hysteresis for tracked faces
    detector_.setScoreThreshold(keepThreshold_);
}

void FaceTrackerVk::collect(uint32_t slot)
{
    if (slot >= slots_ || !pending_[slot]) return;
    uint32_t meta[4];
    std::memcpy(meta, static_cast<const uint8_t*>(readbacks_[slot].mapped) + 48, sizeof(meta));
    faceCount_ = std::min(meta[0], 8u);
    pending_[slot] = false;
}

bool FaceTrackerVk::record(const gfx::CommandFrame& frame, const Frame& f)
{
    if (!ready_ || frame.slot >= slots_ || !f.source || !f.width || !f.height) return false;
    collect(frame.slot); // this slot's previous status: its submission has completed
    VkCommandBuffer cmd = frame.cmd;
    if (!buffersCleared_) {
        // Fresh buffers read as zeros on D3D12; make that explicit here.
        vkCmdFillBuffer(cmd, faces_.buffer, 0, VK_WHOLE_SIZE, 0);
        vkCmdFillBuffer(cmd, shapes_.buffer, 0, VK_WHOLE_SIZE, 0);
        computeBarrier(cmd);
        buffersCleared_ = true;
    }
    const bool sameFrame = haveFrame_ && !f.reset && f.frameId == lastFrameId_;
    double dt = 0.0;
    if (haveFrame_ && !f.reset && !sameFrame) dt = std::clamp(f.ptsMs - lastPts_, 0.0, 250.0);
    const bool detect = !sameFrame;
    const double scale = double(detection_.inputLongSide()) / double(std::max(f.width, f.height));
    const uint32_t width = std::clamp(uint32_t(std::lround(f.width * scale)), 32u, 640u);
    const uint32_t height = std::clamp(uint32_t(std::lround(f.height * scale)), 32u, 640u);
    if (detect) {
        if (!detector_.record(frame, frame.slot, {f.source, f.width, f.height, f.hdr}, width, height)) return false;
        ++detections_;
    }
    uint32_t c[kTrackConstants]{};
    c[0] = width; c[1] = height; c[2] = detector_.candidateCapacity();
    c[3] = (detect ? 1u : 0u) | (f.reset ? 2u : 0u) | (f.still ? 4u : 0u);
    c[4] = bitsOf(float(dt));
    const float stability = std::clamp(detection_.stability, 0.0f, 1.0f);
    c[5] = bitsOf(3.0f + (0.3f - 3.0f) * stability);
    c[6] = bitsOf(0.3f);
    c[7] = bitsOf(120.0f);
    c[8] = bitsOf(120.0f);
    c[9] = detection_.maxFaces;
    c[10] = bitsOf(keepThreshold_);
    c[11] = bitsOf(20.0f + (6.0f - 20.0f) * stability);
    c[12] = bitsOf(4.0f);
    c[13] = bitsOf(80.0f);
    c[14] = bitsOf(threshold_);
    const gfx::PassResource r[] = {gfx::PassResource::uavBuffer(0, faces_.buffer),
        gfx::PassResource::uavBuffer(1, detector_.candidateBuffer(frame.slot))};
    if (!track_.dispatch(frame, r, c, sizeof(c), 1, 1, 1)) return false;
    computeBarrier(cmd);
    const VkBufferCopy status{0, 0, kFaceBytes};
    vkCmdCopyBuffer(cmd, faces_.buffer, readbacks_[frame.slot].buffer, 1, &status);
    barrier(cmd, VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
    pending_[frame.slot] = true;
    // Same rule as Windows: the mesh only runs while faces are (or may be) present.
    const bool meshWanted = f.reset || f.still || faceCount_ > 0 || detections_ <= slots_;
    if (meshReady_ && detect && !meshWanted && !meshCleared_) {
        vkCmdFillBuffer(cmd, shapes_.buffer, 0, VK_WHOLE_SIZE, 0);
        computeBarrier(cmd);
        meshCleared_ = true;
    }
    if (meshReady_ && detect && meshWanted) {
        meshCleared_ = false;
        FaceMeshVk::Frame m;
        m.source = f.source; m.width = f.width; m.height = f.height; m.hdr = f.hdr;
        m.maxFaces = detection_.maxFaces; m.dtMs = float(dt); m.reset = f.reset; m.still = f.still;
        m.restCutoff = 3.0f + (0.3f - 3.0f) * stability;
        m.speedFactor = 20.0f + (6.0f - 20.0f) * stability;
        m.speedCutoff = 4.0f;
        if (!mesh_.record(frame, m)) log::warn("beauty-mesh", "face mesh could not be recorded for this frame");
    }
    if (!sameFrame) { lastPts_ = f.ptsMs; lastFrameId_ = f.frameId; }
    haveFrame_ = true;
    return true;
}

} // namespace veyra::lnx::beauty
