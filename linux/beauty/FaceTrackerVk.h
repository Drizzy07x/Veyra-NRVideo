#pragma once

// Faces for the beauty stage on Vulkan (port of veyra::beauty::FaceTracker):
// YuNet on every new frame, the GPU tracking pass (shaders/BeautyTrack.hlsl)
// and the face mesh of every track, all recorded into the frame's command
// buffer before the stage reads the faces buffer. Only a 64-byte status header
// is read back, when the command slot comes round again, for the interface.

#include "beauty/FaceMeshVk.h"
#include "beauty/YuNetVk.h"
#include "veyra/engine/BeautySettings.h"

#include <filesystem>
#include <string>
#include <vector>

namespace veyra::lnx::beauty {

class FaceTrackerVk {
public:
    struct Frame {
        VkImageView source = VK_NULL_HANDLE; // picture before every effect, SHADER_READ_ONLY_OPTIMAL
        uint32_t width = 0, height = 0;
        bool hdr = false;
        uint64_t frameId = 0;                 // the same source frame is never detected twice
        double ptsMs = 0.0;
        bool reset = false;                   // seek, new stream, discontinuity
        bool still = false;                   // a picture: fresh faces, no smoothing
    };
    static constexpr uint32_t kFaceEntries = 9; // header + eight faces, 64 bytes each

    FaceTrackerVk() = default;
    ~FaceTrackerVk() { shutdown(); }
    FaceTrackerVk(const FaceTrackerVk&) = delete;
    FaceTrackerVk& operator=(const FaceTrackerVk&) = delete;

    bool initialize(gfx::VulkanContext& context, const std::string& shaderDir, const std::filesystem::path& model, std::string& error);
    void shutdown();
    bool ready() const { return ready_; }
    void configure(const veyra::engine::BeautyDetection& detection, float minConfidence);
    bool record(const gfx::CommandFrame& frame, const Frame& f);
    VkBuffer faces() const { return faces_.buffer; }
    VkBuffer shapes() const { return shapes_.buffer; }
    bool meshReady() const { return meshReady_; }
    uint32_t faceCount() const { return faceCount_; }
    const std::string& description() const { return detector_.modelDescription(); }

private:
    void collect(uint32_t slot);

    gfx::VulkanContext* context_ = nullptr;
    YuNetVk detector_;
    FaceMeshVk mesh_;
    gfx::ComputePass track_;
    gfx::Buffer faces_, shapes_;
    std::vector<gfx::Buffer> readbacks_;
    std::vector<bool> pending_;
    veyra::engine::BeautyDetection detection_{};
    float threshold_ = 0.6f, keepThreshold_ = 0.45f;
    uint32_t slots_ = 0;
    bool ready_ = false, haveFrame_ = false, meshReady_ = false, meshCleared_ = false, buffersCleared_ = false;
    uint64_t lastFrameId_ = 0, detections_ = 0;
    double lastPts_ = 0.0;
    uint32_t faceCount_ = 0;
};

} // namespace veyra::lnx::beauty
