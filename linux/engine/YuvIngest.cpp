#include "engine/YuvIngest.h"

#include "common/Log.h"
#include "veyra/pipeline/ColorGradeTables.h"
#include "veyra/pipeline/ColorMetadata.h"
#include "veyra/pipeline/DolbyVisionP5.h"
#include "veyra/pipeline/HdrToneMap.h"

extern "C" {
#include <libavutil/frame.h>
#include <libavutil/pixfmt.h>
}

#include <algorithm>
#include <bit>
#include <cstring>
#include <format>

namespace veyra::lnx::engine {
namespace {

constexpr const char* kComponent = "yuv-ingest";
constexpr int kConstantCount = 12 + pipeline::kColorGradeConstantCount + pipeline::kDolbyVisionP5ConstantCount;
static_assert(kConstantCount == 60, "YuvToLinearRgb cbuffer layout changed; update the Linux packer");

float uintBits(uint32_t v) { return std::bit_cast<float>(v); }

void copyRows(uint8_t* dst, size_t dstPitch, const uint8_t* src, int srcStride, size_t rowBytes, uint32_t rows,
    uint32_t bytesPerSample, uint32_t shift)
{
    for (uint32_t y = 0; y < rows; ++y) {
        const uint8_t* s = src + ptrdiff_t(y) * srcStride;
        uint8_t* d = dst + y * dstPitch;
        if (shift == 0 || bytesPerSample == 1) {
            std::memcpy(d, s, rowBytes);
        } else {
            const auto* s16 = reinterpret_cast<const uint16_t*>(s);
            auto* d16 = reinterpret_cast<uint16_t*>(d);
            for (size_t x = 0; x < rowBytes / 2; ++x) d16[x] = uint16_t(s16[x] << shift);
        }
    }
}

void interleaveRows(uint8_t* dst, size_t dstPitch, const YuvPlanesView& p, uint32_t chromaW, uint32_t chromaH)
{
    for (uint32_t y = 0; y < chromaH; ++y) {
        const uint8_t* u = p.u + ptrdiff_t(y) * p.uStride;
        const uint8_t* v = p.v + ptrdiff_t(y) * p.vStride;
        uint8_t* d = dst + y * dstPitch;
        if (p.bytesPerSample == 1) {
            for (uint32_t x = 0; x < chromaW; ++x) {
                d[2 * x] = u[x];
                d[2 * x + 1] = v[x];
            }
        } else {
            const auto* u16 = reinterpret_cast<const uint16_t*>(u);
            const auto* v16 = reinterpret_cast<const uint16_t*>(v);
            auto* d16 = reinterpret_cast<uint16_t*>(d);
            for (uint32_t x = 0; x < chromaW; ++x) {
                d16[2 * x] = uint16_t(u16[x] << p.leftShift);
                d16[2 * x + 1] = uint16_t(v16[x] << p.leftShift);
            }
        }
    }
}

} // namespace

bool describeFrame(const AVFrame& f, YuvPlanesView& v)
{
    v = {};
    v.width = uint32_t(f.width);
    v.height = uint32_t(f.height);
    v.luma = f.data[0];
    v.lumaStride = f.linesize[0];
    switch (f.format) {
    case AV_PIX_FMT_NV12:
        v.chroma = f.data[1]; v.chromaStride = f.linesize[1];
        return true;
    case AV_PIX_FMT_P010LE:
        v.chroma = f.data[1]; v.chromaStride = f.linesize[1];
        v.bytesPerSample = 2; v.depth = YuvDepthClass::Ten;
        return true;
    case AV_PIX_FMT_P016LE:
        v.chroma = f.data[1]; v.chromaStride = f.linesize[1];
        v.bytesPerSample = 2; v.depth = YuvDepthClass::Sixteen;
        return true;
    case AV_PIX_FMT_YUV420P: case AV_PIX_FMT_YUVJ420P:
        v.u = f.data[1]; v.v = f.data[2]; v.uStride = f.linesize[1]; v.vStride = f.linesize[2];
        return true;
    case AV_PIX_FMT_YUV420P10LE:
        // LSB-aligned 10-bit -> P010 (MSB aligned) on the staging copy.
        v.u = f.data[1]; v.v = f.data[2]; v.uStride = f.linesize[1]; v.vStride = f.linesize[2];
        v.bytesPerSample = 2; v.leftShift = 6; v.depth = YuvDepthClass::Ten;
        return true;
    case AV_PIX_FMT_YUV420P12LE:
        // 12-bit << 4 is the 16-bit class: legal range 256<<4 = 4096 .. 3760<<4 = 60160.
        v.u = f.data[1]; v.v = f.data[2]; v.uStride = f.linesize[1]; v.vStride = f.linesize[2];
        v.bytesPerSample = 2; v.leftShift = 4; v.depth = YuvDepthClass::Sixteen;
        return true;
    default:
        return false;
    }
}

bool YuvIngest::create(gfx::VulkanContext& context, const std::string& shaderDir, std::string& error)
{
    destroy();
    context_ = &context;
    return pass_.create(context, shaderDir + "/YuvToLinearRgb.spv", error);
}

void YuvIngest::destroy()
{
    if (context_) {
        pass_.destroy();
        context_->destroyImage(luma_);
        context_->destroyImage(chroma_);
    }
    context_ = nullptr;
    loggedFirst_ = false;
}

bool YuvIngest::ensurePlanes(const YuvPlanesView& p)
{
    const uint32_t cw = (p.width + 1) / 2, ch = (p.height + 1) / 2;
    const bool wide = p.bytesPerSample == 2;
    const VkFormat lumaFormat = wide ? VK_FORMAT_R16_UNORM : VK_FORMAT_R8_UNORM;
    if (luma_.valid() && luma_.width == p.width && luma_.height == p.height && luma_.format == lumaFormat) return true;
    context_->waitIdle(); // resize/format change: previous frames may still sample the old planes
    const VkImageUsageFlags usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (!context_->createImage2D(p.width, p.height, lumaFormat, usage, luma_, "yuv-luma") ||
        !context_->createImage2D(cw, ch, wide ? VK_FORMAT_R16G16_UNORM : VK_FORMAT_R8G8_UNORM, usage, chroma_, "yuv-chroma"))
        return false;
    log::info(kComponent, std::format("planes {}x{} {} chroma {}x{}", p.width, p.height, wide ? "R16/RG16" : "R8/RG8", cw, ch));
    return true;
}

void YuvIngest::packConstants(const pipeline::ColorDescription& resolved, const YuvPlanesView& planes, bool hdrWorking,
    float* c)
{
    using namespace pipeline;
    std::fill(c, c + kConstantCount, 0.0f);
    // Mirrors EnhanceGraph.cpp convertInput() YUV branch, field for field.
    c[0] = resolved.range == ColorRange::Full ? 0.0f : resolved.fullRangeChroma ? 2.0f : 1.0f;
    c[1] = resolved.matrix == YuvMatrix::BT2020NCL ? 2.0f : resolved.matrix == YuvMatrix::BT601 ? 0.0f : 1.0f;
    c[2] = resolved.transfer == TransferFunction::HLG ? 5.0f : resolved.transfer == TransferFunction::PQ ? 4.0f
        : float(workingTransferCode(resolved));
    c[3] = float(uint32_t(planes.depth));
    c[4] = uintBits(planes.width);
    c[5] = uintBits(planes.height);
    c[6] = uintBits((hdrWorking ? 1u : 0u) | (resolved.primaries == ColorPrimaries::BT2020 ? 2u : 0u));
    c[7] = uintBits(resolved.reconstructChroma ? std::max(1u, unsigned(resolved.chromaLocation)) : 0u);
    c[8] = resolved.isHdrPath() ? hdrToneMapPeak(resolved).nits : 0.0f;
    c[9] = 203.0f;
    // c[12..31]: colour grade off (flags.x = 0) until the grade UI is ported.
    packDolbyVisionP5Constants(resolved.dolbyVisionP5, c + 12 + kColorGradeConstantCount);
}

bool YuvIngest::record(const gfx::CommandFrame& frame, const YuvPlanesView& p, const pipeline::ColorDescription& color,
    gfx::Image& output, bool hdrWorking)
{
    if (!context_ || !p.luma || (!p.chroma && (!p.u || !p.v)) || p.width == 0 || p.height == 0) return false;
    if (!ensurePlanes(p)) return false;
    const uint32_t cw = (p.width + 1) / 2, ch = (p.height + 1) / 2;
    const size_t lumaRow = size_t(p.width) * p.bytesPerSample;
    const size_t chromaRow = size_t(cw) * 2 * p.bytesPerSample;
    const size_t lumaPitch = (lumaRow + 255) & ~size_t(255);
    const size_t chromaPitch = (chromaRow + 255) & ~size_t(255);
    const size_t lumaBytes = lumaPitch * p.height, chromaBytes = chromaPitch * ch;

    gfx::UploadAlloc staging;
    if (!context_->allocUpload(frame, lumaBytes + chromaBytes, 256, staging)) return false;
    auto* base = static_cast<uint8_t*>(staging.cpu);
    copyRows(base, lumaPitch, p.luma, p.lumaStride, lumaRow, p.height, p.bytesPerSample, p.leftShift);
    if (p.chroma) copyRows(base + lumaBytes, chromaPitch, p.chroma, p.chromaStride, chromaRow, ch, p.bytesPerSample, p.leftShift);
    else interleaveRows(base + lumaBytes, chromaPitch, p, cw, ch);

    VkCommandBuffer cmd = frame.cmd;
    gfx::VulkanContext::transition(cmd, luma_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    gfx::VulkanContext::transition(cmd, chroma_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    VkBufferImageCopy region{};
    region.bufferOffset = staging.offset;
    region.bufferRowLength = uint32_t(lumaPitch / p.bytesPerSample);
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {p.width, p.height, 1};
    vkCmdCopyBufferToImage(cmd, staging.buffer, luma_.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
    region.bufferOffset = staging.offset + lumaBytes;
    region.bufferRowLength = uint32_t(chromaPitch / (2 * p.bytesPerSample));
    region.imageExtent = {cw, ch, 1};
    vkCmdCopyBufferToImage(cmd, staging.buffer, chroma_.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
    gfx::VulkanContext::transition(cmd, luma_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    gfx::VulkanContext::transition(cmd, chroma_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    gfx::VulkanContext::transition(cmd, output, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

    float constants[kConstantCount];
    packConstants(color, p, hdrWorking, constants);
    const gfx::PassResource resources[] = {
        gfx::PassResource::srv(0, luma_.view),
        gfx::PassResource::srv(1, chroma_.view),
        gfx::PassResource::uav(0, output.view),
    };
    const auto& group = pass_.reflection().localSize;
    if (!pass_.dispatch(frame, resources, constants, sizeof(constants), (p.width + group[0] - 1) / group[0],
            (p.height + group[1] - 1) / group[1]))
        return false;
    if (!loggedFirst_) {
        loggedFirst_ = true;
        log::info(kComponent, std::format("first frame {}x{} depth={} range={} matrix={} transfer={} hdrWorking={}",
            p.width, p.height, int(p.depth), constants[0], constants[1], constants[2], hdrWorking ? 1 : 0));
    }
    return true;
}

} // namespace veyra::lnx::engine
