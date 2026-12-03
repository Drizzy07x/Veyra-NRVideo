#pragma once

// MediaPipe face landmark network (468 points, v0.8.9, Apache-2.0) on Vulkan:
// the Linux counterpart of veyra::beauty::FaceMeshGpu. The TFLite file is read
// with the shared TfliteLite reader and planned exactly like on Windows; the
// kernels are the unmodified shaders/BeautyMesh*.hlsl. For every tracked face
// it crops the frame, runs the network for all faces at once and writes the
// outlines (contour, eyes, brows, lips) the node passes mask with. Nothing is
// read back.

#include "gfx/ComputePass.h"
#include "gfx/VulkanContext.h"

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace veyra::lnx::beauty {

class FaceMeshVk {
public:
    struct Frame {
        VkImageView source = VK_NULL_HANDLE; // linear RGBA float picture, SHADER_READ_ONLY_OPTIMAL
        uint32_t width = 0, height = 0;
        bool hdr = false;
        uint32_t maxFaces = 8;
        float dtMs = 0.0f;
        bool reset = false, still = false;
        float restCutoff = 1.65f, speedFactor = 13.0f, speedCutoff = 4.0f;
    };

    static constexpr uint32_t kInputSize = 192, kLandmarks = 468, kShapeEntries = 128, kMaxFaces = 8;
    static constexpr uint64_t kShapeBytes = uint64_t(kMaxFaces) * kShapeEntries * 8;
    static constexpr float kCropScale = 1.44f; // see FaceMeshGpu.h

    FaceMeshVk();
    ~FaceMeshVk();
    FaceMeshVk(const FaceMeshVk&) = delete;
    FaceMeshVk& operator=(const FaceMeshVk&) = delete;

    // `faces` (structured 64-byte entries, read) and `shapes` (written) belong to the tracker.
    bool initialize(gfx::VulkanContext& context, const std::string& shaderDir, const std::filesystem::path& model,
        VkBuffer faces, VkBuffer shapes, std::string& error);
    void shutdown();
    bool ready() const;
    const std::string& description() const;
    bool record(const gfx::CommandFrame& frame, const Frame& f);
    // Test hook, synchronous: the network alone on `count` crops (192 x 192 x 3 RGB 0..1,
    // NHWC); `output` gets count x (1404 landmark values, then the face flag logit).
    bool runNetwork(const std::vector<float>& input, uint32_t count, std::vector<float>& output, std::string& error);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace veyra::lnx::beauty
