#pragma once

// YuNet face detector (OpenCV Zoo, MIT) on Vulkan: the Linux counterpart of
// veyra::beauty::YuNetGpu. The network is read from the ONNX file with the
// shared OnnxLite reader and planned exactly like on Windows (same layer list,
// weight packing and buffer sharing); the kernels are the unmodified
// shaders/BeautyYuNet*.hlsl compiled to SPIR-V. Everything is recorded into the
// caller's command buffer; only the bounded candidate list may be copied to a
// host buffer (tests).

#include "gfx/ComputePass.h"
#include "gfx/VulkanContext.h"
#include <array>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace veyra::lnx::beauty {

// Same fields as veyra::beauty::FaceBox / YuNetConfig (that header includes D3D12).
struct FaceBox {
    float x = 0, y = 0, w = 0, h = 0;      // detector-input pixels, top-left origin
    std::array<float, 10> landmarks{};      // right eye, left eye, nose, right / left mouth corner
    float score = 0;
    uint32_t id = 0;                        // scale << 24 | anchor index: tie-break only
};

struct YuNetConfig {
    uint32_t maxWidth = 640, maxHeight = 640; // largest padded input (multiples of 32)
    uint32_t ringSlots = 3;
    uint32_t candidateCapacity = 1024;
    float scoreThreshold = 0.6f;
    float nmsThreshold = 0.3f;
    bool readback = true;
};
void nonMaxSuppression(std::vector<FaceBox>& boxes, float iouThreshold);

class YuNetVk {
public:
    struct Source {
        VkImageView view = VK_NULL_HANDLE;  // linear RGBA float picture in SHADER_READ_ONLY_OPTIMAL
        uint32_t width = 0, height = 0;
        bool hdr = false;                   // scRGB working space
    };

    YuNetVk();
    ~YuNetVk();
    YuNetVk(const YuNetVk&) = delete;
    YuNetVk& operator=(const YuNetVk&) = delete;

    bool initialize(gfx::VulkanContext& context, const std::string& shaderDir, const std::filesystem::path& model,
        const YuNetConfig& config, std::string& error);
    void shutdown();
    bool ready() const;

    // Prep + network + decode into this slot's candidate list (and its host copy when
    // config.readback). detWidth/detHeight: content size, padded to a multiple of 32.
    bool record(const gfx::CommandFrame& frame, uint32_t slot, const Source& source, uint32_t detWidth, uint32_t detHeight);
    // After the submission completed: candidates -> NMS -> faces sorted by score.
    bool collect(uint32_t slot, std::vector<FaceBox>& faces, uint32_t* rawCandidates = nullptr);

    VkBuffer candidateBuffer(uint32_t slot) const;
    uint64_t candidateBufferBytes() const;
    uint32_t candidateCapacity() const;
    void setScoreThreshold(float threshold);
    const std::string& modelDescription() const;

    // Test hooks: the padded input tensor (BGR0 float4, channel-last) and the merged
    // 16-channel head of stride 8 << scale, as device buffers with their sizes.
    VkBuffer inputBuffer() const;
    VkBuffer headBuffer(uint32_t scale) const;
    uint64_t bufferBytes(VkBuffer buffer) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace veyra::lnx::beauty
