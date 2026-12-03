#pragma once

// Graph ingress for the Linux path: uploads one decoded 4:2:0 frame (luma +
// interleaved chroma, the NV12/P010 contract of the Windows ingress) and runs
// the unmodified YuvToLinearRgb shader into an RGBA16F working image.
//
// Root constants are packed exactly like EnhanceGraph.cpp's YUV branch
// (12 header floats + colour grade + Dolby Vision P5 block), so shader edits
// stay in sync on both platforms.

#include "gfx/ComputePass.h"
#include "gfx/VulkanContext.h"
#include "veyra/pipeline/FrameDescription.h"

#include <cstdint>
#include <string>

struct AVFrame;

namespace veyra::lnx::engine {

// Bit-depth class written to colorParams0.w (see YuvToLinearRgb.hlsl).
enum class YuvDepthClass : uint8_t { Eight = 0, Ten = 1, Sixteen = 2 };

struct YuvPlanesView {
    // CPU planes in the upload layout. Chroma is interleaved (U,V).
    const uint8_t* luma = nullptr;
    const uint8_t* chroma = nullptr;     // NV12/P010 interleaved, or null when planar
    const uint8_t* u = nullptr;          // planar 4:2:0
    const uint8_t* v = nullptr;
    int lumaStride = 0, chromaStride = 0, uStride = 0, vStride = 0;
    uint32_t width = 0, height = 0;
    uint32_t bytesPerSample = 1;         // 1 or 2
    uint32_t leftShift = 0;              // planar 10/12-bit samples -> MSB aligned
    YuvDepthClass depth = YuvDepthClass::Eight;
};

bool describeFrame(const AVFrame& frame, YuvPlanesView& view);

class YuvIngest {
public:
    bool create(gfx::VulkanContext& context, const std::string& shaderDir, std::string& error);
    void destroy();

    // Records staging copy + plane upload + conversion into `output`
    // (RGBA16F, STORAGE). `hdrWorking` keeps scRGB (1.0 = 80 nits) for an HDR
    // sink; false tone-maps HDR sources to SDR in the shader like Windows.
    bool record(const gfx::CommandFrame& frame, const YuvPlanesView& planes,
        const pipeline::ColorDescription& color, gfx::Image& output, bool hdrWorking = false);

    // Exposed for the self-test.
    static void packConstants(const pipeline::ColorDescription& color, const YuvPlanesView& planes,
        bool hdrWorking, float* out60);

private:
    bool ensurePlanes(const YuvPlanesView& planes);

    gfx::VulkanContext* context_ = nullptr;
    gfx::ComputePass pass_;
    gfx::Image luma_, chroma_;
    YuvDepthClass planeDepth_ = YuvDepthClass::Eight;
    bool loggedFirst_ = false;
};

} // namespace veyra::lnx::engine
