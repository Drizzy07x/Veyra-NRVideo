// SPDX-License-Identifier: GPL-3.0-only
#include "engine/EffectChain.h"

#include "common/Log.h"
#include "beauty/FaceTrackerVk.h"
#include "beauty/ModelPaths.h"
#include "veyra/pipeline/SmaaLookupTables.h"

#include "../../third_party/nis/NIS_Config.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <filesystem>
#include <format>

namespace veyra::lnx::engine {
namespace {
using veyra::engine::AntiAliasMethod;
using veyra::engine::AntiAliasTemporal;
namespace smaa = veyra::pipeline::smaa;
constexpr const char* kComponent = "effects";
constexpr VkFormat kWorking = VK_FORMAT_R16G16B16A16_SFLOAT;
constexpr VkFormat kTable = VK_FORMAT_R32G32B32A32_SFLOAT;

// Same values as src/pipeline/AntiAliasPass.cpp.
constexpr const char* kFxaaShaders[] = {"AaFxaa3", "AaFxaa4", "AaFxaa5"};
constexpr const char* kSmaaWeightShaders[] = {"AaSmaaWeightsLow", "AaSmaaWeightsMedium", "AaSmaaWeightsHigh", "AaSmaaWeightsUltra"};
constexpr float kSmaaThresholds[] = {0.15f, 0.1f, 0.1f, 0.05f};
constexpr const char* kFxaaTiers[] = {"medium", "high", "ultra"};
constexpr const char* kSmaaTiers[] = {"low", "medium", "high", "ultra"};
constexpr float kT2xIndices[2][4] = {{1, 1, 1, 0}, {2, 2, 2, 0}};
constexpr float kX4Indices[4][4] = {{5, 3, 1, 3}, {4, 6, 2, 3}, {3, 5, 1, 4}, {6, 4, 2, 4}};
constexpr uint32_t kAaConstantCount = 16;

// NIS block size (NIS_BLOCK_WIDTH / NIS_BLOCK_HEIGHT in shaders/Nis.hlsl).
constexpr uint32_t kNisBlockWidth = 32, kNisBlockHeight = 24;
#include <cstddef>
static_assert(offsetof(NISConfig, reserved1) + sizeof(float) == 28 * sizeof(float), "NISConfig must match the NisConstants cbuffer");

float bits(uint32_t v) { return std::bit_cast<float>(v); }
uint32_t groups(uint32_t n, uint32_t size) { return (n + size - 1) / size; }

veyra::engine::ColorSettings effectiveColor(const veyra::engine::ColorSettings& settings, bool lutLoaded)
{
    // An unresolved or rejected LUT is dropped and the rest of the grade runs,
    // like ColorGradeInstance does on Windows.
    auto effective = settings;
    if (effective.hasLut() && !lutLoaded) {
        effective.lutName = {};
        effective.lutStrength = 100;
        effective.lutInputSpace = veyra::engine::ColorSettings::kLutInputCineon;
    }
    return effective;
}

bool detailWanted(const veyra::engine::ColorSettings& s)
{
    return s.enabled && (s.texture != 0 || s.clarity != 0 || s.dehaze != 0);
}
} // namespace

EffectChain::EffectChain() = default;
EffectChain::~EffectChain() { destroy(); }

bool EffectChain::create(gfx::VulkanContext& context, const std::string& shaderDir, std::string& error)
{
    context_ = &context;
    shaderDir_ = shaderDir;
    VkSamplerCreateInfo s{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    s.addressModeU = s.addressModeV = s.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    s.maxLod = 0;
    s.magFilter = s.minFilter = VK_FILTER_NEAREST;
    if (vkCreateSampler(context.device(), &s, nullptr, &pointClamp_) != VK_SUCCESS) {
        error = "effects: point sampler";
        return false;
    }
    s.magFilter = s.minFilter = VK_FILTER_LINEAR;
    if (vkCreateSampler(context.device(), &s, nullptr, &linearClamp_) != VK_SUCCESS) {
        error = "effects: linear sampler";
        return false;
    }
    // The D3D12 passes use UNORM8 edges/weights/counts; fall back to FP16
    // where a driver cannot store to them (values are in 0..1 either way).
    constexpr VkFormatFeatureFlags2 storage = VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT;
    if (!context.formatSupports(r8g8_, storage)) r8g8_ = VK_FORMAT_R16G16_SFLOAT;
    if (!context.formatSupports(rgba8_, storage)) rgba8_ = kWorking;
    if (!context.formatSupports(r16_, storage)) r16_ = VK_FORMAT_R32_SFLOAT;
    return true;
}

void EffectChain::destroy()
{
    if (!context_) return;
    tracker_.reset();
    trackerTried_ = false;
    context_->destroyBuffer(beautyRegion_);
    for (gfx::ComputePass* p : {&beautyRoi_, &beautyStats_, &beautyBlur_, &beautyApply_}) p->destroy();
    for (gfx::Image* i : {&beautyOut_, &beautyLowA_, &beautyLowB_}) context_->destroyImage(*i);
    for (gfx::ComputePass* p : {&denoisePass_, &gradePass_, &detailReduce_, &detailBlur_, &detailApply_, &aaLuma_,
             &aaFxaa_, &aaSmaaEdges_, &aaSmaaWeights_, &aaSmaaBlend_, &aaTemporal_, &aaMlaaEdges_, &aaMlaaCounts_,
             &aaMlaaBlend_, &scaleBlit_, &nisPass_})
        p->destroy();
    for (gfx::Image* i : {&denoiseOut_, &gradeOut_, &curveTable_, &hueTable_, &lumTable_, &detailCopy_, &detailLowA_,
             &detailLowB_, &aaLumaImage_, &aaEdges_, &aaWeights_, &aaCounts_, &aaCurrent_, &aaHistory_, &aaOut_,
             &smaaArea_, &smaaSearch_, &lutImage_, &nisPrepared_, &nisOut_, &nisCoefScale_, &nisCoefUsm_})
        context_->destroyImage(*i);
    if (pointClamp_) vkDestroySampler(context_->device(), pointClamp_, nullptr);
    if (linearClamp_) vkDestroySampler(context_->device(), linearClamp_, nullptr);
    pointClamp_ = linearClamp_ = VK_NULL_HANDLE;
    smaaLookupsReady_ = nisCoefReady_ = false;
    tablesDirty_ = true;
    lutDirty_ = lutSize_ > 0;
    context_ = nullptr;
}

bool EffectChain::setSettings(const EffectSettings& settings)
{
    if (auto e = settings.validate(); !e.empty()) {
        log::warn(kComponent, "settings rejected: " + e);
        return false;
    }
    if (settings.color != settings_.color) {
        loadLut(settings.color);
        const auto effective = effectiveColor(settings.color, lutSize_ > 0);
        tables_ = pipeline::ColorGradeTables::bake(effective);
        auto withoutExposure = effective;
        withoutExposure.exposure = 0;
        exposureOnly_ = !tables_.identity && pipeline::ColorGradeTables::bake(withoutExposure).identity;
        tables_.exposureOnly = exposureOnly_;
        tablesDirty_ = true;
    }
    if (!settings_.antiAlias.sameStructure(settings.antiAlias)) aaHistoryValid_ = false;
    settings_ = settings;
    log::info(kComponent, "settings: " + describe());
    return true;
}

void EffectChain::loadLut(const veyra::engine::ColorSettings& color)
{
    if (!color.hasLut()) {
        lutSize_ = 0;
        lutLoadedName_.clear();
        return;
    }
    const std::wstring name = color.lutNameString();
    if (name == lutLoadedName_) return; // same file: keep the uploaded grid (or the earlier rejection)
    lutLoadedName_ = name;
    lutSize_ = 0;
    veyra::engine::ColorLutData data;
    const std::string utf8 = std::filesystem::path(name).string();
    if (!lutResolver_ || !lutResolver_(name, data) || !data.valid()) {
        log::warn(kComponent, std::format("LUT \"{}\" could not be resolved; the rest of the grade runs", utf8));
        return;
    }
    const size_t cells = size_t(data.size) * data.size * data.size;
    lutRgba_.assign(cells * 4, 1.0f);
    for (size_t i = 0; i < cells; ++i)
        for (int c = 0; c < 3; ++c) lutRgba_[i * 4 + c] = data.rgb[i * 3 + c];
    lutSize_ = data.size;
    lutDirty_ = true;
    log::info(kComponent, std::format("LUT \"{}\" loaded ({}^3{})", utf8, data.size,
        data.title.empty() ? "" : ", " + data.title));
}

bool EffectChain::active() const
{
    return settings_.denoiseEnabled || settings_.beauty.enabled || (settings_.color.enabled && !tables_.identity) ||
           detailWanted(settings_.color) || settings_.antiAlias.enabled || settings_.upscaler == Upscaler::Nis;
}

std::string describeEffects(const EffectSettings& settings)
{
    std::string out;
    auto add = [&](const std::string& s) { out += (out.empty() ? "" : " -> ") + s; };
    if (settings.denoiseEnabled)
        add(std::format("denoise(luma={:.2f} chroma={:.2f})", settings.denoise.luma, settings.denoise.chroma));
    if (settings.color.enabled) {
        std::string colour = settings.color.neutral() ? "colour(neutral)" : "colour";
        if (settings.color.hasLut())
            colour += std::format(" LUT {} {:.0f}%", std::filesystem::path(settings.color.lutNameString()).string(),
                settings.color.lutStrength);
        add(colour);
    }
    if (settings.beauty.enabled) {
        const auto& b = settings.beauty;
        add(std::format("beauty(restore={}{} smooth={}{})", b.restore ? "on " : "off", b.restore ? std::format("{:.0f}%", b.restoreStrength * 100) : "",
            b.smooth ? "on " : "off", b.smooth ? std::format("{:.0f}%", b.smoothAmount * 100) : ""));
    }
    const auto& aa = settings.antiAlias;
    if (aa.enabled) {
        switch (aa.method) {
        case AntiAliasMethod::Fxaa: add(std::format("FXAA {}", aa.quality < 3 ? kFxaaTiers[aa.quality] : "?")); break;
        case AntiAliasMethod::Smaa:
            add(std::format("SMAA {}{}", aa.quality < 4 ? kSmaaTiers[aa.quality] : "?",
                !aa.usesTemporal() ? "" : aa.temporal == AntiAliasTemporal::T2x ? " T2x" : " 4x"));
            break;
        case AntiAliasMethod::Mlaa: add(std::format("MLAA {:.2f}/{:.2f}", aa.mlaaThreshold, aa.mlaaStrength)); break;
        default: add("AA ?"); break;
        }
    }
    if (settings.upscaler == Upscaler::Nis) add(std::format("NIS sharpness={:.2f}", settings.nisSharpness));
    return out.empty() ? "off" : out;
}

std::string EffectChain::describe() const { return describeEffects(settings_); }

bool EffectChain::pass(gfx::ComputePass& p, const char* name)
{
    if (p.valid() && p.name() == name) return true;
    // Another kernel for this pass (quality tier, HDR mode): frames already submitted may still
    // run the old pipeline, so it goes only once the GPU is idle (a settings edit, not per frame).
    if (p.valid()) context_->waitIdle();
    p.destroy();
    std::string error;
    const std::string path = (std::filesystem::path(shaderDir_) / (std::string(name) + ".spv")).string();
    if (!p.create(*context_, path, error)) {
        log::error(kComponent, std::format("{}: {}", name, error));
        return false;
    }
    return true;
}

bool EffectChain::ensureImage(gfx::Image& image, uint32_t width, uint32_t height, VkFormat format, const char* name)
{
    if (image.valid() && image.width == width && image.height == height && image.format == format) return true;
    if (image.valid()) {
        // Only on a size/structure change: earlier frames may still read it.
        context_->waitIdle();
        context_->destroyImage(image);
    }
    return context_->createImage2D(width, height, format,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        image, name);
}

bool EffectChain::uploadImage(const gfx::CommandFrame& frame, gfx::Image& image, const void* data, size_t rowBytes,
    uint32_t width, uint32_t height, uint32_t depth)
{
    const size_t bytes = rowBytes * height * depth;
    gfx::UploadAlloc alloc;
    if (!context_->allocUpload(frame, bytes, 16, alloc)) return false;
    std::memcpy(alloc.cpu, data, bytes);
    gfx::VulkanContext::transition(frame.cmd, image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_COPY_BIT,
        VK_ACCESS_2_TRANSFER_WRITE_BIT);
    VkBufferImageCopy region{};
    region.bufferOffset = alloc.offset;
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {width, height, depth};
    vkCmdCopyBufferToImage(frame.cmd, alloc.buffer, image.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
    readable(frame.cmd, image);
    return true;
}

void EffectChain::readable(VkCommandBuffer cmd, gfx::Image& image)
{
    gfx::VulkanContext::transition(cmd, image, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
}

void EffectChain::writable(VkCommandBuffer cmd, gfx::Image& image)
{
    gfx::VulkanContext::transition(cmd, image, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
}

gfx::Image* EffectChain::record(const gfx::CommandFrame& frame, gfx::Image& source, uint32_t outputWidth,
    uint32_t outputHeight, bool reset, bool hdrWorking)
{
    if (!context_) return nullptr;
    if (reset) {
        aaHistoryValid_ = false;
        aaFrame_ = 0;
    }
    gfx::Image* current = &source;
    auto step = [&](gfx::Image* next) {
        if (!next) return false;
        current = next;
        return true;
    };
    if (settings_.denoiseEnabled && !step(runDenoise(frame, *current, hdrWorking))) return nullptr;
    if (settings_.color.enabled && (!tables_.identity || detailWanted(settings_.color)) &&
        !step(runColor(frame, *current, hdrWorking)))
        return nullptr;
    if (settings_.beauty.enabled && !step(runBeauty(frame, *current, source, hdrWorking, reset))) return nullptr;
    if (settings_.antiAlias.enabled && !step(runAntiAlias(frame, *current, hdrWorking, reset))) return nullptr;
    if (settings_.upscaler == Upscaler::Nis && outputWidth && outputHeight &&
        !step(runNis(frame, *current, outputWidth, outputHeight, hdrWorking)))
        return nullptr;
    readable(frame.cmd, *current);
    return current;
}

gfx::Image* EffectChain::runDenoise(const gfx::CommandFrame& frame, gfx::Image& input, bool hdrWorking)
{
    const uint32_t w = input.width, h = input.height;
    if (!pass(denoisePass_, "VideoDenoise") || !ensureImage(denoiseOut_, w, h, kWorking, "denoise-out")) return nullptr;
    readable(frame.cmd, input);
    writable(frame.cmd, denoiseOut_);
    const float c[8] = {bits(w), bits(h), settings_.denoise.luma, settings_.denoise.chroma, hdrWorking ? 1.0f : 0.0f};
    const gfx::PassResource r[] = {gfx::PassResource::srv(0, input.view), gfx::PassResource::uav(0, denoiseOut_.view)};
    if (!denoisePass_.dispatch(frame, r, c, sizeof(c), groups(w, 8), groups(h, 8))) return nullptr;
    return &denoiseOut_;
}

gfx::Image* EffectChain::runColor(const gfx::CommandFrame& frame, gfx::Image& input, bool hdrWorking)
{
    using Tables = pipeline::ColorGradeTables;
    const uint32_t w = input.width, h = input.height;
    if (!pass(gradePass_, "ColorGradePass") || !ensureImage(gradeOut_, w, h, kWorking, "grade-out")) return nullptr;
    if (!curveTable_.valid()) {
        const VkImageUsageFlags usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        if (!context_->createImage2D(Tables::kCurveEntries, 1, kTable, usage, curveTable_, "grade-curve") ||
            !context_->createImage2D(Tables::kHueEntries, 1, kTable, usage, hueTable_, "grade-hue") ||
            !context_->createImage2D(Tables::kLumEntries, 1, kTable, usage, lumTable_, "grade-lum"))
            return nullptr;
        tablesDirty_ = true;
    }
    const bool useLut = lutSize_ > 0 && settings_.color.hasLut();
    if (useLut && (lutDirty_ || !lutImage_.valid() || lutImage_.width != uint32_t(lutSize_))) {
        if (lutImage_.valid() && lutImage_.width != uint32_t(lutSize_)) {
            context_->waitIdle();
            context_->destroyImage(lutImage_);
        }
        const uint32_t n = uint32_t(lutSize_);
        if (!lutImage_.valid() &&
            !context_->createImage(VK_IMAGE_VIEW_TYPE_3D, n, n, n, VK_FORMAT_R32G32B32A32_SFLOAT,
                VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, lutImage_, "grade-lut"))
            return nullptr;
        if (!uploadImage(frame, lutImage_, lutRgba_.data(), size_t(n) * 16, n, n, n)) return nullptr;
        lutDirty_ = false;
    }
    if (tablesDirty_) {
        if (!uploadImage(frame, curveTable_, tables_.curve.data(), Tables::kCurveEntries * 16, Tables::kCurveEntries, 1) ||
            !uploadImage(frame, hueTable_, tables_.hue.data(), Tables::kHueEntries * 16, Tables::kHueEntries, 1) ||
            !uploadImage(frame, lumTable_, tables_.lum.data(), Tables::kLumEntries * 16, Tables::kLumEntries, 1))
            return nullptr;
        tablesDirty_ = false;
    }
    readable(frame.cmd, input);
    writable(frame.cmd, gradeOut_);
    float c[4 + pipeline::kColorGradeConstantCount] = {bits(w), bits(h), hdrWorking ? 80.0f / 203.0f : 1.0f,
        exposureOnly_ ? 1.0f : 0.0f};
    pipeline::packColorGradeConstants(tables_, c + 4);
    // t11: the 3D LUT when one is loaded, otherwise the pass dummy (strength is 0 then).
    const gfx::PassResource r[] = {gfx::PassResource::srv(0, input.view), gfx::PassResource::uav(0, gradeOut_.view),
        gfx::PassResource::srv(8, curveTable_.view), gfx::PassResource::srv(9, hueTable_.view),
        gfx::PassResource::srv(10, lumTable_.view)};
    const gfx::PassResource withLut[] = {r[0], r[1], r[2], r[3], r[4], gfx::PassResource::srv(11, lutImage_.view)};
    const bool bound = useLut && lutImage_.valid();
    if (!gradePass_.dispatch(frame, bound ? std::span<const gfx::PassResource>(withLut) : std::span<const gfx::PassResource>(r),
            c, sizeof(c), groups(w, 16), groups(h, 16)))
        return nullptr;
    if (detailWanted(settings_.color) && !runColorDetail(frame, gradeOut_, hdrWorking)) return nullptr;
    return &gradeOut_;
}

// Port of ColorDetailPass::run (texture / clarity / dehaze), in place on `target`.
bool EffectChain::runColorDetail(const gfx::CommandFrame& frame, gfx::Image& target, bool hdrWorking)
{
    const uint32_t w = target.width, h = target.height;
    const uint32_t block = std::clamp<uint32_t>(h / 135u, 4u, 32u);
    const uint32_t lw = groups(w, block), lh = groups(h, block);
    if (!pass(detailReduce_, "ColorDetailReduce") || !pass(detailBlur_, "ColorDetailBlur") ||
        !pass(detailApply_, "ColorDetailApply") || !ensureImage(detailCopy_, w, h, kWorking, "detail-copy") ||
        !ensureImage(detailLowA_, lw, lh, kWorking, "detail-low-a") ||
        !ensureImage(detailLowB_, lw, lh, kWorking, "detail-low-b"))
        return false;
    detailBlock_ = block;
    VkCommandBuffer cmd = frame.cmd;
    const auto& s = settings_.color;
    const float workingToScene = hdrWorking ? 80.0f / 203.0f : 1.0f;

    gfx::VulkanContext::transition(cmd, target, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_2_COPY_BIT,
        VK_ACCESS_2_TRANSFER_READ_BIT);
    gfx::VulkanContext::transition(cmd, detailCopy_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_COPY_BIT,
        VK_ACCESS_2_TRANSFER_WRITE_BIT);
    VkImageCopy copy{};
    copy.srcSubresource = copy.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    copy.extent = {w, h, 1};
    vkCmdCopyImage(cmd, target.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, detailCopy_.image,
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
    readable(cmd, detailCopy_);

    if (s.clarity != 0 || s.dehaze > 0) {
        writable(cmd, detailLowA_);
        const float reduce[8] = {bits(w), bits(h), bits(lw), bits(lh), bits(block), workingToScene, 0, 0};
        const gfx::PassResource rr[] = {gfx::PassResource::srv(0, detailCopy_.view), gfx::PassResource::uav(0, detailLowA_.view)};
        if (!detailReduce_.dispatch(frame, rr, reduce, sizeof(reduce), groups(lw, 8), groups(lh, 8))) return false;
        for (int p = 0; p < 2; ++p) {
            gfx::Image& from = p == 0 ? detailLowA_ : detailLowB_;
            gfx::Image& to = p == 0 ? detailLowB_ : detailLowA_;
            readable(cmd, from);
            writable(cmd, to);
            const float blur[8] = {bits(lw), bits(lh), bits(p == 0 ? 1u : 0u), bits(p == 0 ? 0u : 1u), 0, 0, 0, 0};
            const gfx::PassResource br[] = {gfx::PassResource::srv(0, from.view), gfx::PassResource::uav(0, to.view)};
            if (!detailBlur_.dispatch(frame, br, blur, sizeof(blur), groups(lw, 8), groups(lh, 8))) return false;
        }
    }
    readable(cmd, detailLowA_);
    writable(cmd, target);
    const float ring = float(std::max(1u, (h + 540u) / 1080u)) * 2.0f;
    const float apply[12] = {bits(w), bits(h), bits(lw), bits(lh), float(block), workingToScene,
        std::clamp(s.texture / 100.0f, -1.0f, 1.0f), std::clamp(s.clarity / 100.0f, -1.0f, 1.0f),
        std::clamp(s.dehaze / 100.0f, -1.0f, 1.0f), ring, 0, 0};
    const gfx::PassResource ar[] = {gfx::PassResource::srv(0, detailCopy_.view), gfx::PassResource::srv(1, detailLowA_.view),
        gfx::PassResource::uav(0, target.view)};
    return detailApply_.dispatch(frame, ar, apply, sizeof(apply), groups(w, 16), groups(h, 16));
}

// Port of AntiAliasPass (FXAA / SMAA (+ temporal) / MLAA).
gfx::Image* EffectChain::runAntiAlias(const gfx::CommandFrame& frame, gfx::Image& input, bool hdrWorking, bool reset)
{
    const auto& aa = settings_.antiAlias;
    const uint32_t w = input.width, h = input.height;
    VkCommandBuffer cmd = frame.cmd;
    if (!pass(aaLuma_, "AaLuma") || !ensureImage(aaLumaImage_, w, h, r16_, "aa-luma") ||
        !ensureImage(aaOut_, w, h, kWorking, "aa-out"))
        return nullptr;
    if (reset) aaHistoryValid_ = false;

    float c[kAaConstantCount]{};
    c[0] = bits(w);
    c[1] = bits(h);
    c[2] = 1.0f / float(w);
    c[3] = 1.0f / float(h);
    c[4] = hdrWorking ? 80.0f / 203.0f : 1.0f;
    c[5] = aa.method == AntiAliasMethod::Smaa && aa.quality < 4 ? kSmaaThresholds[aa.quality]
         : aa.method == AntiAliasMethod::Mlaa                   ? aa.mlaaThreshold
                                                                : 0.0f;
    c[6] = aa.mlaaStrength;
    c[7] = aa.historyWeight;
    if (aa.usesTemporal())
        std::memcpy(c + 8, aa.temporal == AntiAliasTemporal::T2x ? kT2xIndices[aaFrame_ & 1] : kX4Indices[aaFrame_ & 3],
            sizeof(float) * 4);
    c[12] = aa.historyRejection;
    c[13] = aaHistoryValid_ ? 1.0f : 0.0f;
    const uint32_t gx = groups(w, 8), gy = groups(h, 8);
    const gfx::PassResource samplers[] = {gfx::PassResource::samplerAt(0, pointClamp_),
        gfx::PassResource::samplerAt(1, linearClamp_)};

    auto run = [&](gfx::ComputePass& p, gfx::Image& target, std::initializer_list<gfx::Image*> reads) {
        std::vector<gfx::PassResource> r(samplers, samplers + 2);
        uint32_t reg = 0;
        for (gfx::Image* read : reads) {
            readable(cmd, *read);
            r.push_back(gfx::PassResource::srv(reg++, read->view));
        }
        writable(cmd, target);
        r.push_back(gfx::PassResource::uav(0, target.view));
        return p.dispatch(frame, r, c, sizeof(c), gx, gy);
    };

    if (!run(aaLuma_, aaLumaImage_, {&input})) return nullptr;
    switch (aa.method) {
    case AntiAliasMethod::Fxaa:
        if (!pass(aaFxaa_, kFxaaShaders[std::min<uint8_t>(aa.quality, 2)]) || !run(aaFxaa_, aaOut_, {&input, &aaLumaImage_}))
            return nullptr;
        break;
    case AntiAliasMethod::Smaa: {
        // As in AntiAliasPass: 8-bit edges / weights for low and medium, FP16 for high and ultra.
        const bool wide = aa.quality >= 2;
        if (!pass(aaSmaaEdges_, "AaSmaaEdges") || !pass(aaSmaaWeights_, kSmaaWeightShaders[std::min<uint8_t>(aa.quality, 3)]) ||
            !pass(aaSmaaBlend_, "AaSmaaBlend") ||
            !ensureImage(aaEdges_, w, h, wide ? VK_FORMAT_R16G16_SFLOAT : r8g8_, "smaa-edges") ||
            !ensureImage(aaWeights_, w, h, wide ? kWorking : rgba8_, "smaa-weights"))
            return nullptr;
        if (!smaaLookupsReady_) {
            const VkImageUsageFlags usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            if (!context_->createImage2D(smaa::kAreaTexWidth, smaa::kAreaTexHeight, VK_FORMAT_R8G8_UNORM, usage, smaaArea_, "smaa-area") ||
                !context_->createImage2D(smaa::kSearchTexWidth, smaa::kSearchTexHeight, VK_FORMAT_R8_UNORM, usage, smaaSearch_, "smaa-search") ||
                !uploadImage(frame, smaaArea_, smaa::kAreaTex, smaa::kAreaTexPitch, smaa::kAreaTexWidth, smaa::kAreaTexHeight) ||
                !uploadImage(frame, smaaSearch_, smaa::kSearchTex, smaa::kSearchTexPitch, smaa::kSearchTexWidth, smaa::kSearchTexHeight))
                return nullptr;
            smaaLookupsReady_ = true;
        }
        if (!run(aaSmaaEdges_, aaEdges_, {&aaLumaImage_}) ||
            !run(aaSmaaWeights_, aaWeights_, {&aaEdges_, &smaaArea_, &smaaSearch_}))
            return nullptr;
        if (!aa.usesTemporal()) {
            if (!run(aaSmaaBlend_, aaOut_, {&input, &aaWeights_})) return nullptr;
            break;
        }
        if (!pass(aaTemporal_, "AaTemporalResolve") || !ensureImage(aaCurrent_, w, h, kWorking, "smaa-current") ||
            !ensureImage(aaHistory_, w, h, kWorking, "smaa-history") ||
            !run(aaSmaaBlend_, aaCurrent_, {&input, &aaWeights_}) ||
            !run(aaTemporal_, aaOut_, {&aaCurrent_, &aaHistory_}))
            return nullptr;
        gfx::VulkanContext::transition(cmd, aaOut_, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_2_COPY_BIT,
            VK_ACCESS_2_TRANSFER_READ_BIT);
        gfx::VulkanContext::transition(cmd, aaHistory_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_COPY_BIT,
            VK_ACCESS_2_TRANSFER_WRITE_BIT);
        VkImageCopy copy{};
        copy.srcSubresource = copy.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.extent = {w, h, 1};
        vkCmdCopyImage(cmd, aaOut_.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, aaHistory_.image,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
        aaHistoryValid_ = true;
        break;
    }
    case AntiAliasMethod::Mlaa:
        if (!pass(aaMlaaEdges_, "AaMlaaEdges") || !pass(aaMlaaCounts_, "AaMlaaCounts") || !pass(aaMlaaBlend_, "AaMlaaBlend") ||
            !ensureImage(aaEdges_, w, h, r8g8_, "mlaa-edges") || !ensureImage(aaCounts_, w, h, rgba8_, "mlaa-counts") ||
            !run(aaMlaaEdges_, aaEdges_, {&aaLumaImage_}) || !run(aaMlaaCounts_, aaCounts_, {&aaEdges_}) ||
            !run(aaMlaaBlend_, aaOut_, {&input, &aaLumaImage_, &aaCounts_}))
            return nullptr;
        break;
    default:
        return nullptr;
    }
    ++aaFrame_;
    return &aaOut_;
}

// Port of NisScaler: optional ScaleBlit prepare (SDR: sRGB encode, and bring
// enlargements beyond 2x into NIS's 1x..2x range), then the NIS kernel.
gfx::Image* EffectChain::runNis(const gfx::CommandFrame& frame, gfx::Image& input, uint32_t outW, uint32_t outH,
    bool hdrWorking)
{
    const uint32_t srcW = input.width, srcH = input.height;
    const uint32_t inW = std::clamp(srcW, (outW + 1) / 2, outW), inH = std::clamp(srcH, (outH + 1) / 2, outH);
    const char* shader = hdrWorking ? "NisHdr" : "NisSdr";
    if (!pass(nisPass_, shader) || !ensureImage(nisOut_, outW, outH, kWorking, "nis-out")) return nullptr;
    const uint32_t key[5] = {srcW, srcH, outW, outH, std::bit_cast<uint32_t>(settings_.nisSharpness) ^ (hdrWorking ? 1u : 0u)};
    if (std::memcmp(key, nisKey_, sizeof(key)) != 0) {
        NISConfig config{};
        if (!NVScalerUpdateConfig(config, settings_.nisSharpness, 0, 0, inW, inH, inW, inH, 0, 0, outW, outH, outW, outH,
                hdrWorking ? NISHDRMode::Linear : NISHDRMode::None)) {
            log::error(kComponent, std::format("NIS config rejected {}x{} -> {}x{}", inW, inH, outW, outH));
            return nullptr;
        }
        std::memcpy(nisConstants_, &config, sizeof(nisConstants_));
        std::memcpy(nisKey_, key, sizeof(key));
        nisInW_ = inW;
        nisInH_ = inH;
        log::info(kComponent, std::format("NIS {}x{} (filter input {}x{}) -> {}x{} sharpness={:.2f} {}", srcW, srcH, inW,
            inH, outW, outH, settings_.nisSharpness, hdrWorking ? "linear HDR" : "SDR"));
    }
    if (!nisCoefReady_) {
        // Each phase is eight floats split across two RGBA32F texels.
        const VkImageUsageFlags usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        if (!context_->createImage2D(2, uint32_t(kPhaseCount), kTable, usage, nisCoefScale_, "nis-coef-scale") ||
            !context_->createImage2D(2, uint32_t(kPhaseCount), kTable, usage, nisCoefUsm_, "nis-coef-usm") ||
            !uploadImage(frame, nisCoefScale_, coef_scale, 2 * 16, 2, uint32_t(kPhaseCount)) ||
            !uploadImage(frame, nisCoefUsm_, coef_usm, 2 * 16, 2, uint32_t(kPhaseCount)))
            return nullptr;
        nisCoefReady_ = true;
    }
    gfx::Image* filterInput = &input;
    if (!hdrWorking || srcW != inW || srcH != inH) {
        if (!pass(scaleBlit_, "ScaleBlit") || !ensureImage(nisPrepared_, inW, inH, kWorking, "nis-prepared")) return nullptr;
        readable(frame.cmd, input);
        writable(frame.cmd, nisPrepared_);
        const float resize[8] = {bits(srcW), bits(srcH), bits(inW), bits(inH), hdrWorking ? 0.0f : 1.0f, 0, 0, 0};
        const gfx::PassResource r[] = {gfx::PassResource::srv(0, input.view), gfx::PassResource::uav(0, nisPrepared_.view)};
        if (!scaleBlit_.dispatch(frame, r, resize, sizeof(resize), groups(inW, 16), groups(inH, 16))) return nullptr;
        filterInput = &nisPrepared_;
    }
    readable(frame.cmd, *filterInput);
    writable(frame.cmd, nisOut_);
    const gfx::PassResource r[] = {gfx::PassResource::srv(0, filterInput->view), gfx::PassResource::srv(1, nisCoefScale_.view),
        gfx::PassResource::srv(2, nisCoefUsm_.view), gfx::PassResource::samplerAt(1, linearClamp_),
        gfx::PassResource::uav(0, nisOut_.view)};
    if (!nisPass_.dispatch(frame, r, nisConstants_, sizeof(nisConstants_), groups(outW, kNisBlockWidth),
            groups(outH, kNisBlockHeight)))
        return nullptr;
    return &nisOut_;
}

uint32_t EffectChain::beautyFaceCount() const { return tracker_ && tracker_->ready() ? tracker_->faceCount() : 0; }

// Port of pipeline::BeautyPass::dispatch with the faces of the shared tracker. The
// output starts as a copy of the input, so every pixel outside this frame's face
// region is unchanged; BeautyRoi sizes the other dispatches to that region.
gfx::Image* EffectChain::runBeauty(const gfx::CommandFrame& frame, gfx::Image& input, gfx::Image& original, bool hdrWorking, bool reset)
{
    const auto& s = settings_.beauty;
    if (!trackerTried_) {
        trackerTried_ = true;
        std::string error;
        auto tracker = std::make_unique<beauty::FaceTrackerVk>();
        const auto model = beauty::locateFaceModel();
        if (model.empty() || !tracker->initialize(*context_, shaderDir_, model, error)) {
            beautyNotice_ = model.empty() ? "face model not installed (face_detection_yunet_2023mar.onnx; see docs/LINUX.md)"
                                          : "face detector failed: " + error;
            log::warn(kComponent, "beauty off: " + beautyNotice_);
        } else {
            tracker_ = std::move(tracker);
            if (!tracker_->meshReady()) beautyNotice_ = "face mesh model not installed: faces use an oval mask";
        }
    }
    if (!tracker_) return &input;
    const uint32_t w = input.width, h = input.height;
    VkCommandBuffer cmd = frame.cmd;
    const auto computeBarrier = [&](bool indirect) {
        VkMemoryBarrier2 b{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        b.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        b.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
        b.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | (indirect ? VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT : 0);
        b.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT | (indirect ? VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT : 0);
        VkDependencyInfo d{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        d.memoryBarrierCount = 1;
        d.pMemoryBarriers = &b;
        vkCmdPipelineBarrier2(cmd, &d);
    };

    // Faces of this frame, from the picture before every effect.
    tracker_->configure(settings_.beautyDetection, s.minConfidence);
    readable(cmd, original);
    beauty::FaceTrackerVk::Frame tf;
    tf.source = original.view; tf.width = original.width; tf.height = original.height; tf.hdr = hdrWorking;
    tf.frameId = frameId_; tf.ptsMs = framePtsMs_; tf.reset = frameInfoSet_ ? frameDiscontinuity_ : reset; tf.still = frameStill_;
    if (!tracker_->record(frame, tf)) {
        log::error(kComponent, "face tracking could not be recorded");
        return nullptr;
    }
    computeBarrier(false);

    // Resources at this size (statistics grid of about 540 rows whatever the size).
    const uint32_t scale = std::clamp(uint32_t(std::lround(double(h) / 540.0)), 1u, 8u);
    const uint32_t lowW = (w + scale - 1) / scale, lowH = (h + scale - 1) / scale;
    if (!pass(beautyRoi_, "BeautyRoi") || !pass(beautyStats_, "BeautyStats") || !pass(beautyBlur_, "BeautyBlur") ||
        !pass(beautyApply_, "BeautyApply") || !ensureImage(beautyOut_, w, h, kWorking, "beauty-out") ||
        !ensureImage(beautyLowA_, lowW, lowH, kWorking, "beauty-low-a") || !ensureImage(beautyLowB_, lowW, lowH, kWorking, "beauty-low-b"))
        return nullptr;
    if (!beautyRegion_.buffer &&
        !context_->createBuffer(64, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT, false, beautyRegion_, "beauty-region"))
        return nullptr;

    // Output = input outside the region.
    gfx::VulkanContext::transition(cmd, input, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_2_COPY_BIT,
        VK_ACCESS_2_TRANSFER_READ_BIT);
    gfx::VulkanContext::transition(cmd, beautyOut_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_COPY_BIT,
        VK_ACCESS_2_TRANSFER_WRITE_BIT);
    VkImageCopy copy{};
    copy.srcSubresource = copy.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    copy.extent = {w, h, 1};
    vkCmdCopyImage(cmd, input.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, beautyOut_.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
    const bool restore = s.restoreActive();
    const bool smooth = s.smoothActive();
    const bool mask = s.enabled && s.showMask;
    if (!restore && !smooth && !mask) {
        readable(cmd, beautyOut_);
        return &beautyOut_;
    }

    // Constants: BeautyPass::constants.
    constexpr uint32_t kRestore = 1, kSmooth = 2, kRestoreSkin = 4, kAllSkin = 8, kShowMask = 16, kOriginal = 32;
    uint32_t flags = kOriginal; // the original (ingest output) always holds this frame here
    if (restore) flags |= kRestore;
    if (smooth) flags |= kSmooth;
    if (s.restoreScope == veyra::engine::BeautyRestoreScope::Skin) flags |= kRestoreSkin;
    if (s.scope == veyra::engine::BeautyScope::AllSkin) flags |= kAllSkin;
    if (mask) flags |= kShowMask;
    const float sigma = std::max(s.radius * float(h) / 1080.0f, 0.25f);
    uint32_t c[32] = {w, h, original.width, original.height, lowW, lowH, scale, flags,
        std::bit_cast<uint32_t>(hdrWorking ? 80.0f / 203.0f : 1.0f),
        std::bit_cast<uint32_t>(s.restoreStrength), std::bit_cast<uint32_t>(s.regionExpand), std::bit_cast<uint32_t>(s.feather),
        std::bit_cast<uint32_t>(s.strength), std::bit_cast<uint32_t>(s.smoothAmount), std::bit_cast<uint32_t>(s.detail),
        std::bit_cast<uint32_t>(s.texture), std::bit_cast<uint32_t>(s.brighten), std::bit_cast<uint32_t>(sigma / float(scale)),
        std::bit_cast<uint32_t>(0.012f - 0.010f * s.detail), std::bit_cast<uint32_t>(s.minConfidence),
        std::bit_cast<uint32_t>(s.hueCenter), std::bit_cast<uint32_t>(s.hueRange), std::bit_cast<uint32_t>(s.satMin),
        std::bit_cast<uint32_t>(s.satMax), std::bit_cast<uint32_t>(s.lumaMin), std::bit_cast<uint32_t>(s.lumaMax),
        std::bit_cast<uint32_t>(s.softness), 0, 8, 0, 0, 0};
    readable(cmd, input);
    readable(cmd, original);
    const VkBuffer faces = tracker_->faces(), shapes = tracker_->shapes(), region = beautyRegion_.buffer;
    const auto common = [&](std::vector<gfx::PassResource> r) {
        r.push_back(gfx::PassResource::srvBuffer(2, faces));
        r.push_back(gfx::PassResource::srvBuffer(5, shapes));
        r.push_back(gfx::PassResource::samplerAt(0, pointClamp_));
        r.push_back(gfx::PassResource::samplerAt(1, linearClamp_));
        return r;
    };
    // Region of this frame as dispatch arguments (full size at 0, statistics grid at 12).
    {
        const auto r = common({gfx::PassResource::uavBuffer(0, region)});
        if (!beautyRoi_.dispatch(frame, r, c, sizeof(c), 1, 1, 1)) return nullptr;
        computeBarrier(true);
    }
    if (smooth) {
        writable(cmd, beautyLowA_);
        const auto stats = common({gfx::PassResource::srv(0, input.view), gfx::PassResource::srv(1, original.view),
            gfx::PassResource::srvBuffer(3, region), gfx::PassResource::uav(0, beautyLowA_.view)});
        if (!beautyStats_.dispatchIndirect(frame, stats, c, sizeof(c), region, 12)) return nullptr;
        for (uint32_t p = 0; p < 4; ++p) {
            gfx::Image& from = (p & 1) ? beautyLowB_ : beautyLowA_;
            gfx::Image& to = (p & 1) ? beautyLowA_ : beautyLowB_;
            readable(cmd, from);
            writable(cmd, to);
            c[27] = p;
            const auto blur = common({gfx::PassResource::srv(0, from.view), gfx::PassResource::srvBuffer(3, region),
                gfx::PassResource::uav(0, to.view)});
            if (!beautyBlur_.dispatchIndirect(frame, blur, c, sizeof(c), region, 12)) return nullptr;
        }
        c[27] = 0;
        readable(cmd, beautyLowA_);
    }
    writable(cmd, beautyOut_);
    const auto apply = common({gfx::PassResource::srv(0, input.view), gfx::PassResource::srv(1, original.view),
        gfx::PassResource::srvBuffer(3, region), gfx::PassResource::srv(4, beautyLowA_.view), gfx::PassResource::uav(0, beautyOut_.view)});
    if (!beautyApply_.dispatchIndirect(frame, apply, c, sizeof(c), region, 0)) return nullptr;
    readable(cmd, beautyOut_);
    return &beautyOut_;
}

} // namespace veyra::lnx::engine
