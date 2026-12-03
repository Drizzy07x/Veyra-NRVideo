#pragma once

// Linux effect chain behind the YUV ingest. Ports the vendor-neutral passes
// of the Windows EnhanceGraph with their shaders and constant layouts
// unchanged:
//
//   source (RGBA16F linear) -> VideoDenoise -> ColorGradePass (+ texture /
//   clarity / dehaze detail) -> anti-aliasing (FXAA / SMAA (+T2x/4x) / MLAA)
//   -> NIS scale + sharpen to the presentation rectangle
//
// The order is the Windows source-size list order without NR/SR (video
// denoise, colour, anti-aliasing) followed by the enlargement. Every stage
// writes its own RGBA16F image; nothing is read back to the CPU.

#include "engine/EffectSettings.h"
#include "gfx/ComputePass.h"
#include "gfx/VulkanContext.h"
#include "veyra/engine/ColorLut.h"
#include "veyra/pipeline/ColorGradeTables.h"

#include <functional>
#include <memory>

namespace veyra::lnx::beauty { class FaceTrackerVk; }

#include <memory>
#include <string>

namespace veyra::lnx::engine {

// Human-readable chain, e.g. "denoise(...) -> colour -> SMAA high -> NIS ...".
std::string describeEffects(const EffectSettings& settings);

class EffectChain {
public:
    EffectChain();
    ~EffectChain();
    EffectChain(const EffectChain&) = delete;
    EffectChain& operator=(const EffectChain&) = delete;

    bool create(gfx::VulkanContext& context, const std::string& shaderDir, std::string& error);
    void destroy();

    // Invalid settings are rejected (logged) and the previous ones stay.
    bool setSettings(const EffectSettings& settings);
    const EffectSettings& settings() const { return settings_; }
    // True when any pass would change the picture (otherwise record() returns `source`).
    bool active() const;

    // Records the chain for one frame. `outputWidth/Height` is the size the
    // picture is shown at (letterboxed rectangle in swapchain pixels); only
    // the NIS stage uses it. `reset` drops temporal history (seek, new
    // stream, discontinuity). Returns the image to present (read layout
    // SHADER_READ_ONLY_OPTIMAL), or nullptr on failure.
    gfx::Image* record(const gfx::CommandFrame& frame, gfx::Image& source, uint32_t outputWidth,
        uint32_t outputHeight, bool reset, bool hdrWorking = false);

    std::string describe() const;

    // Identity of the frame the next record() processes (beauty: a repeated frame keeps
    // its faces; pts drives the tracking filters). `still`: a picture, not a stream.
    // `discontinuity`: seek / new stream (the record() reset also covers redraws of a still
    // frame, which must keep their faces).
    void setFrameInfo(uint64_t id, double ptsMs, bool discontinuity, bool still = false)
    {
        frameId_ = id; framePtsMs_ = ptsMs; frameDiscontinuity_ = discontinuity; frameStill_ = still; frameInfoSet_ = true;
    }
    // Faces the tracker reported a few frames ago (status readback), for the interface.
    uint32_t beautyFaceCount() const;
    // Empty when the beauty models are present (or beauty was never used).
    const std::string& beautyNotice() const { return beautyNotice_; }

    // Resolves ColorSettings::lutName to a parsed .cube (the shared
    // ColorLutStore). Without a resolver, or when it fails, the LUT is dropped
    // and the rest of the grade runs - the Windows ColorGradeInstance rule.
    using LutResolver = std::function<bool(const std::wstring& name, veyra::engine::ColorLutData& out)>;
    void setLutResolver(LutResolver resolver) { lutResolver_ = std::move(resolver); }
    // Size of the loaded LUT (0: none).
    int lutSize() const { return lutSize_; }
    // Forces the next setSettings() to re-read the LUT file (re-import under the same name).
    void invalidateLut()
    {
        lutLoadedName_.clear();
        lutSize_ = 0;
        settings_.color.clearLut(); // the next setSettings() sees a colour change
    }

private:
    void loadLut(const veyra::engine::ColorSettings& color);
    bool pass(gfx::ComputePass& pass, const char* name);
    bool ensureImage(gfx::Image& image, uint32_t width, uint32_t height, VkFormat format, const char* name);
    bool uploadImage(const gfx::CommandFrame& frame, gfx::Image& image, const void* data, size_t rowBytes,
        uint32_t width, uint32_t height, uint32_t depth = 1);
    void readable(VkCommandBuffer cmd, gfx::Image& image);
    void writable(VkCommandBuffer cmd, gfx::Image& image);

    gfx::Image* runDenoise(const gfx::CommandFrame& frame, gfx::Image& input, bool hdrWorking);
    gfx::Image* runColor(const gfx::CommandFrame& frame, gfx::Image& input, bool hdrWorking);
    bool runColorDetail(const gfx::CommandFrame& frame, gfx::Image& target, bool hdrWorking);
    gfx::Image* runAntiAlias(const gfx::CommandFrame& frame, gfx::Image& input, bool hdrWorking, bool reset);
    gfx::Image* runBeauty(const gfx::CommandFrame& frame, gfx::Image& input, gfx::Image& original, bool hdrWorking, bool reset);
    gfx::Image* runNis(const gfx::CommandFrame& frame, gfx::Image& input, uint32_t outW, uint32_t outH, bool hdrWorking);

    gfx::VulkanContext* context_ = nullptr;
    std::string shaderDir_;
    EffectSettings settings_;
    VkSampler pointClamp_ = VK_NULL_HANDLE;
    VkSampler linearClamp_ = VK_NULL_HANDLE;
    VkFormat r8g8_ = VK_FORMAT_R8G8_UNORM, rgba8_ = VK_FORMAT_R8G8B8A8_UNORM, r16_ = VK_FORMAT_R16_SFLOAT;

    // Video denoise.
    gfx::ComputePass denoisePass_;
    gfx::Image denoiseOut_;

    // Colour grade.
    gfx::ComputePass gradePass_;
    gfx::Image gradeOut_;
    gfx::Image curveTable_, hueTable_, lumTable_;
    pipeline::ColorGradeTables tables_;
    bool exposureOnly_ = false;
    bool tablesDirty_ = true;
    // 3D LUT (t11): RGBA32F size^3, uploaded once per change.
    LutResolver lutResolver_;
    gfx::Image lutImage_;
    std::vector<float> lutRgba_;
    std::wstring lutLoadedName_;
    int lutSize_ = 0;
    bool lutDirty_ = false;
    // Texture / clarity / dehaze (ColorDetailPass).
    gfx::ComputePass detailReduce_, detailBlur_, detailApply_;
    gfx::Image detailCopy_, detailLowA_, detailLowB_;
    uint32_t detailBlock_ = 0;

    // Anti-aliasing (AntiAliasPass).
    gfx::ComputePass aaLuma_, aaFxaa_, aaSmaaEdges_, aaSmaaWeights_, aaSmaaBlend_, aaTemporal_,
        aaMlaaEdges_, aaMlaaCounts_, aaMlaaBlend_;
    std::string aaFxaaName_, aaWeightsName_;
    gfx::Image aaLumaImage_, aaEdges_, aaWeights_, aaCounts_, aaCurrent_, aaHistory_, aaOut_;
    gfx::Image smaaArea_, smaaSearch_;
    bool smaaLookupsReady_ = false;
    bool aaHistoryValid_ = false;
    uint32_t aaFrame_ = 0;

    // Beauty (port of pipeline::BeautyPass + the shared FaceTracker).
    std::unique_ptr<beauty::FaceTrackerVk> tracker_;
    bool trackerTried_ = false;
    std::string beautyNotice_;
    gfx::ComputePass beautyRoi_, beautyStats_, beautyBlur_, beautyApply_;
    gfx::Buffer beautyRegion_;
    gfx::Image beautyOut_, beautyLowA_, beautyLowB_;
    uint64_t frameId_ = 0;
    double framePtsMs_ = 0.0;
    bool frameStill_ = false, frameDiscontinuity_ = false, frameInfoSet_ = false;

    // NIS.
    gfx::ComputePass scaleBlit_, nisPass_;
    std::string nisName_;
    gfx::Image nisPrepared_, nisOut_, nisCoefScale_, nisCoefUsm_;
    bool nisCoefReady_ = false;
    float nisConstants_[28]{};
    uint32_t nisKey_[5]{};   // srcW, srcH, outW, outH, sharpness bits
    uint32_t nisInW_ = 0, nisInH_ = 0;
};

} // namespace veyra::lnx::engine
