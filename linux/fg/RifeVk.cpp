// SPDX-License-Identifier: GPL-3.0-only
#include "fg/RifeVk.h"

#include "beauty/ModelPaths.h"
#include "fg/RifeScale.h"
#include "common/Log.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <format>
#include <map>

namespace veyra::lnx::fg {

namespace {

constexpr const char* kComponent = "rife";

void memoryBarrier(VkCommandBuffer cmd)
{
    VkMemoryBarrier2 b{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    b.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    b.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
    b.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    b.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_READ_BIT |
                      VK_ACCESS_2_TRANSFER_WRITE_BIT;
    VkDependencyInfo d{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    d.memoryBarrierCount = 1;
    d.pMemoryBarriers = &b;
    vkCmdPipelineBarrier2(cmd, &d);
}

uint32_t bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

void splitGroups(uint64_t groups, uint32_t& x, uint32_t& y)
{
    x = uint32_t(std::min<uint64_t>(std::max<uint64_t>(groups, 1), 65535));
    y = uint32_t((groups + x - 1) / x);
}

// Constant blocks: same order and packing as the HLSL cbuffers (arrays and uint4 first, then scalars).
struct Segments {
    uint32_t info[8][4];     // offset, first channel, end channel, space
    uint32_t strides[8][4];  // n, c, y, x
};
struct ConvConstants {
    Segments seg;
    uint32_t inDims[4], resStrides[4];
    uint32_t resOffset, resSpace, outOffset, outSpace, outChannels, outH, outW, kernelSize, stride, pad;
    uint32_t weightOffset4, biasOffset, betaOffset, flags, groupsX, ocGroups, alpha, nBase;
};
struct EltwiseConstants {
    uint32_t outDims[4], outStrides[4], aStrides[4], bStrides[4];
    uint32_t aOffset, bOffset, outOffset, total, aSpace, bSpace, outSpace, code, blocksize, groupsX, alpha, pad0;
    uint32_t cStrides[4], kStrides[4];
    uint32_t cOffset, cSpace, second, out2Offset, out2Space, kOffset, kSpace, pad1;
};
struct ResizeConstants {
    Segments seg;
    uint32_t inDims[4];
    uint32_t outOffset, outSpace, outH, outW, scaleY, scaleX, alignCorners, groupsX, total, segments, pad0, pad1;
    uint32_t warpInfo[4][4], warpStrides[4][4], warpDims[4], flowStrides[4];
    uint32_t flowOffset, flowSpace, warpAlign, warpBorder, warpScaleX, warpScaleY, pad2, pad3;
    uint32_t upInfo[4][4], upStrides[4][4], upDims[4];
    uint32_t upScaleX, upScaleY, pad4, pad5;
};
struct GridConstants {
    Segments seg;
    uint32_t inDims[4], gridStrides[4];
    uint32_t gridOffset, gridSpace, outOffset, outSpace, outH, outW, alignCorners, border, groupsX, flowGrid, scaleX, scaleY;
};

void put4(uint32_t (&dst)[4], const int64_t (&src)[4])
{
    for (int k = 0; k < 4; ++k) dst[k] = uint32_t(src[k]);
}

void fillSegments(Segments& s, const Operand& op)
{
    uint32_t start = 0;
    for (size_t k = 0; k < op.parts.size() && k < 8; ++k) {
        const TensorView& v = op.parts[k];
        s.info[k][0] = uint32_t(v.offset);
        s.info[k][1] = start;
        start += uint32_t(v.dims[1]);
        s.info[k][2] = start;
        s.info[k][3] = uint32_t(v.space);
        put4(s.strides[k], v.strides);
    }
}

const char* kindName(StepOp op)
{
    switch (op) {
    case StepOp::Conv: return "conv";
    case StepOp::Deconv: return "deconv";
    case StepOp::Resize: return "resize";
    case StepOp::GridSample: return "grid";
    default: return "eltwise";
    }
}

} // namespace

struct RifeNet::Impl {
    gfx::VulkanContext* context = nullptr;
    std::string modelName;
    Plan plan;
    gfx::Buffer arena, constants, staging, input, output;
    bool constantsUploaded = false;
    // Conv variants (shaders/RifeNetConv.hlsl defines) and the sub-pixel deconvolution.
    enum ConvVariant { Plain, PlainOct4, Split4, Split16, Deconv2x, Deconv2xOct4, VariantCount };
    gfx::ComputePass convs[VariantCount];
    // Register-blocked 3x3 convolutions: [stride 1/2][px 2/4][split 1/4/16].
    gfx::ComputePass conv3[2][2][3];
    bool wideShared = true;   // 64 KiB of groupshared memory (the 4-pixel conv3 kernels)
    gfx::ComputePass eltwise, resize, grid;
    // Cooperative-matrix convolution (shaders/RifeNetConvCoop.hlsl) and its fp16 weight blocks.
    gfx::ComputePass coopConv;
    gfx::Buffer weightsH, stagingH;
    std::vector<uint16_t> halfWeights;
    std::vector<uint32_t> coopOffset;   // per step: fp16 block offset, or kNoCoop
    static constexpr uint32_t kNoCoop = 0xffffffffu;
    uint64_t deconvCellsMin = 4096;     // sub-pixel deconvolution from this many cells x groups (RX 7700)
    uint64_t splitBelow = 256;          // blocked 3x3: split the channels below this many workgroups
    uint32_t forcedPx = 0;              // VEYRA_FG_PX: 1 = plain kernels, 2 / 4 = blocked (tuning)
    EncoderReuse reuse = EncoderReuse::None;
    bool ok = false;
    VkQueryPool queries = VK_NULL_HANDLE;
    uint32_t queryCount = 0;
    bool profiling = false, profiled = false;
    double timestampPeriodNs = 1.0;

    bool create(const std::string& shaderDir, const std::filesystem::path& path, uint32_t height, uint32_t width, float scale, std::string& error)
    {
        const uint32_t multiple = uint32_t(64.0f / scale);
        if (!height || !width || height % multiple || width % multiple) {
            error = std::format("RIFE input {}x{} is not a multiple of {}", width, height, multiple);
            return false;
        }
        if (!context->float16Storage()) { error = "the GPU lacks fp16 storage buffers (shaderFloat16 + storageBuffer16BitAccess)"; return false; }
        std::vector<uint8_t> bytes;
        ::veyra::beauty::OnnxModel model;
        if (!::veyra::beauty::readFileBytes(path, bytes, error) || !::veyra::beauty::parseOnnx(bytes, model, error)) {
            error = std::format("{}: {}", path.string(), error);
            return false;
        }
        modelName = path.stem().string();
        if (!applyRifeScale(model, scale, error)) { error = std::format("{}: {}", modelName, error); return false; }
        if (scale != 1.0f) modelName += std::format(" scale {}", scale);
        if (!buildPlan(model, height, width, plan, error)) { error = std::format("{}: {}", modelName, error); return false; }

        const VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        const VkDeviceSize planeBytes = VkDeviceSize(height) * width * 4;
        const VkDeviceSize constBytes = VkDeviceSize(std::max<size_t>(plan.constants.size(), 4)) * 4;
        if (!context->createBuffer(plan.arenaElements * 2, usage, false, arena, "rife-arena") ||
            !context->createBuffer(planeBytes * 7, usage, false, input, "rife-input") ||
            !context->createBuffer(planeBytes * 3, usage, false, output, "rife-output") ||
            !context->createBuffer(constBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false, constants, "rife-constants") ||
            !context->createBuffer(constBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true, staging, "rife-constants-staging") || !staging.mapped) {
            error = std::format("RIFE buffer allocation failed (arena {} MB, constants {} MB)", plan.arenaElements * 2 >> 20, constBytes >> 20);
            return false;
        }
        std::memcpy(staging.mapped, plan.constants.data(), plan.constants.size() * 4);

        const std::filesystem::path dir(shaderDir);
        const char* const convFiles[VariantCount] = {"RifeNetConv", "RifeNetConvOct4", "RifeNetConvSplit4", "RifeNetConvSplit16",
            "RifeNetDeconv2x", "RifeNetDeconv2xOct4"};
        for (int v = 0; v < VariantCount; ++v)
            if (!convs[v].create(*context, (dir / (std::string(convFiles[v]) + ".spv")).string(), error)) return false;
        // The 4-pixel split kernels use 64 KiB of groupshared memory: RADV allows it, NVIDIA (48 KiB)
        // and many Intel GPUs (32 KiB) do not, and creating them there would fail frame
        // generation. Those devices use the 2-pixel kernels (32 KiB).
        VkPhysicalDeviceProperties limits{};
        vkGetPhysicalDeviceProperties(context->physicalDevice(), &limits);
        wideShared = limits.limits.maxComputeSharedMemorySize >= 65536;
        for (int st = 0; st < 2; ++st)
            for (int px = 0; px < 2; ++px)
                for (int sp = 0; sp < 3; ++sp) {
                    if (px == 1 && !wideShared) continue;
                    const std::string name = std::format("RifeNetConv3s{}p{}{}.spv", st + 1, px ? 4 : 2, sp == 0 ? "" : sp == 1 ? "k4" : "k16");
                    if (!conv3[st][px][sp].create(*context, (dir / name).string(), error)) return false;
                }
        if (const char* v = std::getenv("VEYRA_FG_PX")) forcedPx = uint32_t(std::atoi(v));
        if (const char* v = std::getenv("VEYRA_FG_SPLIT_BELOW")) splitBelow = uint64_t(std::atoll(v));
        if (const char* v = std::getenv("VEYRA_FG_DECONV_MIN")) deconvCellsMin = uint64_t(std::atoll(v));
        if (!eltwise.create(*context, (dir / "RifeNetEltwise.spv").string(), error) ||
            !resize.create(*context, (dir / "RifeNetResize.spv").string(), error) ||
            !grid.create(*context, (dir / "RifeNetGridSample.spv").string(), error))
            return false;

        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(context->physicalDevice(), &props);
        timestampPeriodNs = props.limits.timestampPeriod;
        prepareCoop(dir);
        return true;
    }

    // Experimental, opt-in (VEYRA_FG_COOP=1): cooperative-matrix convolutions where the device has
    // them (16x16x16 fp16, 64 lanes) and the layer has >= 16 channels in and out. Correct (same
    // self-test), but on an RX 7700 they are slower than the FMA kernels (23.8 vs 14.6 ms of
    // convolution at 1920x1088): gathering NCHW input into groupshared tiles costs more than the
    // matrix units save. A channel-blocked, zero-bordered layout would let the tiles load directly.
    void prepareCoop(const std::filesystem::path& dir)
    {
        coopOffset.assign(plan.steps.size(), kNoCoop);
        const char* env = std::getenv("VEYRA_FG_COOP");
        const std::filesystem::path spv = dir / "RifeNetConvCoop.spv";
        std::error_code ec;
        if (!context->cooperativeMatrix64() || !env || std::string(env) != "1" || !std::filesystem::is_regular_file(spv, ec)) return;
        std::string error;
        if (!coopConv.create(*context, spv.string(), error, 64)) {
            log::warn(kComponent, "cooperative-matrix convolution unavailable: " + error);
            return;
        }
        halfWeights.clear();
        uint32_t used = 0;
        for (size_t i = 0; i < plan.steps.size(); ++i) {
            const PlanStep& st = plan.steps[i];
            const uint32_t m = uint32_t(st.out.dims[1]), c = uint32_t(st.source.dims[1]), kk = st.kernel * st.kernel;
            if (st.op != StepOp::Conv || m < 16 || c < 16) continue;
            // [ocTile16][tap][cBlock][16 c][16 oc] fp16, zero padded, from [ocg16][C][tap][16] fp32.
            const uint32_t ocTiles = (m + 31) / 32 * 2, cBlocks = (c + 15) / 16;
            coopOffset[i] = uint32_t(halfWeights.size());
            halfWeights.resize(halfWeights.size() + size_t(ocTiles) * kk * cBlocks * 256, 0);
            uint16_t* dst = halfWeights.data() + coopOffset[i];
            for (uint32_t oc = 0; oc < m; ++oc)
                for (uint32_t ic = 0; ic < c; ++ic)
                    for (uint32_t t = 0; t < kk; ++t) {
                        const float w = plan.constants[size_t(st.weightOffset) + ((size_t(oc / 16) * c + ic) * kk + t) * 16 + oc % 16];
                        const _Float16 h = _Float16(w);
                        uint16_t b;
                        std::memcpy(&b, &h, 2);
                        dst[((size_t(oc / 16) * kk + t) * cBlocks + ic / 16) * 256 + (ic % 16) * 16 + oc % 16] = b;
                    }
            ++used;
        }
        const VkDeviceSize bytes = std::max<VkDeviceSize>(VkDeviceSize(halfWeights.size()) * 2, 16);
        if (!used || !context->createBuffer(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false, weightsH, "rife-weights-f16") ||
            !context->createBuffer(bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true, stagingH, "rife-weights-f16-staging") || !stagingH.mapped) {
            coopOffset.assign(plan.steps.size(), kNoCoop);
            coopConv.destroy();
            return;
        }
        std::memcpy(stagingH.mapped, halfWeights.data(), halfWeights.size() * 2);
        log::info(kComponent, std::format("{} cooperative-matrix convolutions ({:.1f} MB fp16 weights)", used, double(bytes) / 1048576.0));
    }

    void release()
    {
        if (!context) return;
        context->waitIdle();
        for (auto& c : convs) c.destroy();
        for (auto& a : conv3) for (auto& b : a) for (auto& c : b) c.destroy();
        coopConv.destroy();
        context->destroyBuffer(weightsH);
        context->destroyBuffer(stagingH);
        eltwise.destroy();
        resize.destroy();
        grid.destroy();
        for (auto* b : {&arena, &constants, &staging, &input, &output}) context->destroyBuffer(*b);
        if (queries) vkDestroyQueryPool(context->device(), queries, nullptr);
        queries = VK_NULL_HANDLE;
        ok = false;
        constantsUploaded = false;
    }

    // The same bindings for every kernel (shaders/RifeNet.hlsli; t4 only for the cooperative-matrix conv).
    void bindings(gfx::PassResource (&r)[7]) const
    {
        using gfx::PassResource;
        r[0] = PassResource::srvBuffer(0, arena.buffer);
        r[1] = PassResource::srvBuffer(1, constants.buffer);
        r[2] = PassResource::srvBuffer(2, constants.buffer);
        r[3] = PassResource::srvBuffer(3, input.buffer);
        r[4] = PassResource::uavBuffer(0, arena.buffer);
        r[5] = PassResource::uavBuffer(1, output.buffer);
        r[6] = PassResource::srvBuffer(4, weightsH.buffer ? weightsH.buffer : constants.buffer);
    }

    bool dispatchStep(const gfx::CommandFrame& frame, const PlanStep& s, size_t index)
    {
        gfx::PassResource r[7];
        bindings(r);
        switch (s.op) {
        case StepOp::Conv:
        case StepOp::Deconv: {
            ConvConstants c{};
            // Encoder reuse: batch 0 was carried over, only batch 1 runs.
            const bool onlySecond = s.encoder && reuse == EncoderReuse::Shift;
            c.nBase = onlySecond ? 1 : 0;
            const uint32_t batches = onlySecond ? 1u : uint32_t(s.out.dims[0]);
            fillSegments(c.seg, s.source);
            put4(c.inDims, s.source.dims);
            if (s.residual) {
                put4(c.resStrides, s.in[1].strides);
                c.resOffset = uint32_t(s.in[1].offset);
                c.resSpace = uint32_t(s.in[1].space);
            }
            c.outOffset = uint32_t(s.out.offset);
            c.outSpace = uint32_t(s.out.space);
            c.outChannels = uint32_t(s.out.dims[1]);
            c.outH = uint32_t(s.out.dims[2]);
            c.outW = uint32_t(s.out.dims[3]);
            if (s.depthToSpace) {
                // Kernel-space output size: the step's view is the depth-to-space result.
                c.outChannels = uint32_t(s.out.dims[1] * 4);
                c.outH = uint32_t(s.out.dims[2] / 2);
                c.outW = uint32_t(s.out.dims[3] / 2);
            }
            c.kernelSize = s.kernel;
            c.stride = s.stride;
            c.pad = s.pad;
            c.weightOffset4 = uint32_t(s.weightOffset / 4);
            c.biasOffset = uint32_t(s.biasOffset);
            c.betaOffset = uint32_t(s.betaOffset);
            c.flags = (s.residual ? 1u : 0u) | (s.leaky ? 2u : 0u) | (s.op == StepOp::Deconv ? 4u : 0u) | (s.depthToSpace ? 8u : 0u);
            c.ocGroups = (c.outChannels + 15) / 16;
            c.alpha = bits(s.alpha);
            const uint64_t pixels = uint64_t(c.outH) * c.outW;
            if (coopOffset[index] != kNoCoop) {
                c.weightOffset4 = coopOffset[index];
                c.ocGroups = (c.outChannels + 31) / 32;
                uint32_t gx = 0, gy = 0;
                splitGroups((pixels + 63) / 64, gx, gy);
                c.groupsX = gx;
                return coopConv.dispatch(frame, r, &c, sizeof(c), gx, gy, batches * c.ocGroups);
            }
            // Kernel choice from the full batch, so a reuse run sums in the same order as a full one.
            const uint64_t batchGroups = uint64_t(s.out.dims[0]) * c.ocGroups;
            uint32_t px = forcedPx ? forcedPx : blockedPixels(s, pixels, batchGroups);
            if (px == 4 && !wideShared) px = 2;
            if (s.op == StepOp::Conv && s.kernel == 3 && s.pad == 1 && (s.stride == 1 || s.stride == 2) && c.outChannels > 4 &&
                (px == 2 || px == 4)) {
                const uint64_t cells = uint64_t(c.outH) * ((c.outW + px - 1) / px);
                const int sp = (cells + 63) / 64 * batchGroups >= splitBelow ? 0 : cells >= 4096 ? 1 : 2;
                const uint32_t perGroup = sp == 2 ? 16 : 64;
                uint32_t gx = 0, gy = 0;
                splitGroups((cells + perGroup - 1) / perGroup, gx, gy);
                c.groupsX = gx;
                return conv3[s.stride - 1][px == 4][sp].dispatch(frame, r, &c, sizeof(c), gx, gy, batches * c.ocGroups);
            }
            ConvVariant variant = c.outChannels <= 4 ? PlainOct4 : Plain;
            uint32_t perGroup = 64;
            uint64_t cells = pixels;
            if (s.op == StepOp::Deconv && s.kernel == 4 && s.stride == 2 && s.pad == 1 && !s.residual &&
                uint64_t(s.source.dims[2] * s.source.dims[3]) * batchGroups >= deconvCellsMin) {
                variant = c.outChannels <= 4 ? Deconv2xOct4 : Deconv2x;
                cells = uint64_t(s.source.dims[2] * s.source.dims[3]);
            } else if (c.outChannels > 4 && (pixels + 63) / 64 * batchGroups < 1024) {
                variant = pixels >= 4096 ? Split4 : Split16;
                perGroup = variant == Split4 ? 64 : 16;
            }
            uint32_t gx = 0, gy = 0;
            splitGroups((cells + perGroup - 1) / perGroup, gx, gy);
            c.groupsX = gx;
            return convs[variant].dispatch(frame, r, &c, sizeof(c), gx, gy, batches * c.ocGroups);
        }
        case StepOp::Eltwise: {
            EltwiseConstants c{};
            put4(c.outDims, s.out.dims);
            put4(c.outStrides, s.out.strides);
            put4(c.aStrides, s.in[0].strides);
            c.aOffset = uint32_t(s.in[0].offset);
            c.aSpace = uint32_t(s.in[0].space);
            if (s.inputCount > 1) {
                put4(c.bStrides, s.in[1].strides);
                c.bOffset = uint32_t(s.in[1].offset);
                c.bSpace = uint32_t(s.in[1].space);
            }
            c.outOffset = uint32_t(s.out.offset);
            c.outSpace = uint32_t(s.out.space);
            c.total = uint32_t(s.out.count());
            c.code = uint32_t(s.code);
            if (s.inputCount > 2) {
                put4(c.cStrides, s.in[2].strides);
                c.cOffset = uint32_t(s.in[2].offset);
                c.cSpace = uint32_t(s.in[2].space);
            }
            if (s.second) {
                c.second = 1;
                c.out2Offset = uint32_t(s.out2.offset);
                c.out2Space = uint32_t(s.out2.space);
                put4(c.kStrides, s.scale2.strides);
                c.kOffset = uint32_t(s.scale2.offset);
                c.kSpace = uint32_t(s.scale2.space);
            }
            c.blocksize = s.blocksize;
            c.alpha = bits(s.alpha);
            return eltwise.dispatch(frame, r, &c, sizeof(c), uint32_t((s.out.dims[3] + 63) / 64), uint32_t((s.out.dims[2] + 3) / 4),
                uint32_t(s.out.dims[0] * s.out.dims[1]));
        }
        case StepOp::Resize: {
            ResizeConstants c{};
            fillSegments(c.seg, s.source);
            put4(c.inDims, s.source.dims);
            c.outOffset = uint32_t(s.out.offset);
            c.outSpace = uint32_t(s.out.space);
            c.outH = uint32_t(s.out.dims[2]);
            c.outW = uint32_t(s.out.dims[3]);
            c.scaleY = bits(s.scaleY);
            c.scaleX = bits(s.scaleX);
            c.alignCorners = s.alignCorners ? 1 : 0;
            c.total = uint32_t(s.out.count());
            c.segments = uint32_t(s.source.parts.size());
            if (s.hasWarp) {
                Segments w{};
                fillSegments(w, s.warpSource);
                for (int k = 0; k < 4; ++k)
                    for (int q = 0; q < 4; ++q) { c.warpInfo[k][q] = w.info[k][q]; c.warpStrides[k][q] = w.strides[k][q]; }
                put4(c.warpDims, s.warpSource.dims);
                put4(c.flowStrides, s.warpFlow.strides);
                c.flowOffset = uint32_t(s.warpFlow.offset);
                c.flowSpace = uint32_t(s.warpFlow.space);
                c.warpAlign = s.warpAlign ? 1 : 0;
                c.warpBorder = s.warpBorder ? 1 : 0;
                c.warpScaleX = bits(s.warpScaleX);
                c.warpScaleY = bits(s.warpScaleY);
            }
            if (s.hasUpsample) {
                Segments u{};
                fillSegments(u, s.upSource);
                for (int k = 0; k < 4; ++k)
                    for (int q = 0; q < 4; ++q) { c.upInfo[k][q] = u.info[k][q]; c.upStrides[k][q] = u.strides[k][q]; }
                put4(c.upDims, s.upSource.dims);
                c.upScaleX = bits(s.upScaleX);
                c.upScaleY = bits(s.upScaleY);
            }
            return resize.dispatch(frame, r, &c, sizeof(c), (c.outW + 63) / 64, (c.outH + 3) / 4, uint32_t(s.out.dims[0]));
        }
        case StepOp::GridSample: {
            GridConstants c{};
            fillSegments(c.seg, s.source);
            put4(c.inDims, s.source.dims);
            put4(c.gridStrides, s.in[1].strides);
            c.gridOffset = uint32_t(s.in[1].offset);
            c.gridSpace = uint32_t(s.in[1].space);
            c.outOffset = uint32_t(s.out.offset);
            c.outSpace = uint32_t(s.out.space);
            c.outH = uint32_t(s.out.dims[2]);
            c.outW = uint32_t(s.out.dims[3]);
            c.alignCorners = s.alignCorners ? 1 : 0;
            c.border = s.border ? 1 : 0;
            c.flowGrid = s.flowGrid ? 1 : 0;
            c.scaleX = bits(s.scaleX);
            c.scaleY = bits(s.scaleY);
            uint32_t gx = 0, gy = 0;
            splitGroups((uint64_t(c.outH) * c.outW + 63) / 64, gx, gy);
            c.groupsX = gx;
            // The shader takes the pixel from group.y * groupsX + group.x and the batch from z, so
            // pictures above 65535 x 64 pixels (4K) use a second row of groups.
            return grid.dispatch(frame, r, &c, sizeof(c), gx, gy, uint32_t(s.out.dims[0]));
        }
        }
        return false;
    }

    // Pixels per thread for a 3x3 convolution (1 = the plain kernels). Measured on an RX 7700 at
    // 1920x1088 (rife_v4.26): 2 wins almost everywhere (convolutions 15.8 -> 10.3 ms); 4 adds a
    // little on large stride-1 layers; inputs of a few channels gain nothing.
    static uint32_t blockedPixels(const PlanStep& s, uint64_t pixels, uint64_t batchGroups)
    {
        if (s.source.dims[1] < 8) return 1;
        if (s.stride == 1 && pixels >= 32768 && (pixels / 4 + 63) / 64 * batchGroups >= 256) return 4;
        return 2;
    }

    bool record(const gfx::CommandFrame& frame, size_t begin, size_t end)
    {
        if (!ok || begin > end || end > plan.steps.size()) return false;
        VkCommandBuffer cmd = frame.cmd;
        if (!plan.encoderReusable) reuse = EncoderReuse::None;
        if (begin == 0 && reuse == EncoderReuse::Shift) {
            // The later picture's features become the earlier picture's.
            std::vector<VkBufferCopy> copies;
            for (const auto& carry : plan.encoderCarry) copies.push_back({carry.from * 2, carry.to * 2, carry.elements * 2});
            if (!copies.empty()) vkCmdCopyBuffer(cmd, arena.buffer, arena.buffer, uint32_t(copies.size()), copies.data());
            memoryBarrier(cmd);
        }
        if (!constantsUploaded) {
            const VkBufferCopy copy{0, 0, VkDeviceSize(plan.constants.size()) * 4};
            vkCmdCopyBuffer(cmd, staging.buffer, constants.buffer, 1, &copy);
            if (weightsH.buffer) {
                const VkBufferCopy half{0, 0, VkDeviceSize(halfWeights.size()) * 2};
                vkCmdCopyBuffer(cmd, stagingH.buffer, weightsH.buffer, 1, &half);
            }
            memoryBarrier(cmd);
            constantsUploaded = true;
        }
        const bool timing = profiling && queries && begin == 0 && end == plan.steps.size();
        if (timing) {
            context->resetQueries(cmd, queries, 0, queryCount);
            vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, queries, 0);
        }
        for (size_t i = begin; i < end; ++i) {
            if (plan.steps[i].encoder && reuse == EncoderReuse::Same) {
                if (timing) vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, queries, uint32_t(i + 1));
                continue;
            }
            if (!dispatchStep(frame, plan.steps[i], i)) {
                log::error(kComponent, std::format("dispatch failed at step {} ({})", i, plan.steps[i].name));
                return false;
            }
            memoryBarrier(cmd);
            if (timing) vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, queries, uint32_t(i + 1));
        }
        // A later run without timestamps must not hide the profiled one before it is read.
        if (timing) profiled = true;
        return true;
    }

    bool stamps(std::vector<uint64_t>& out, bool wait = true) const
    {
        if (!profiled || !queries) return false;
        out.resize(queryCount);
        return vkGetQueryPoolResults(context->device(), queries, 0, queryCount, out.size() * 8, out.data(), 8,
                   VK_QUERY_RESULT_64_BIT | (wait ? VK_QUERY_RESULT_WAIT_BIT : 0)) == VK_SUCCESS;
    }
};

RifeNet::RifeNet() : impl_(std::make_unique<Impl>()) {}
RifeNet::~RifeNet() { shutdown(); }

bool RifeNet::initialize(gfx::VulkanContext& context, const std::string& shaderDir, const std::filesystem::path& model,
    uint32_t height, uint32_t width, std::string& error, float scale)
{
    shutdown();
    impl_->context = &context;
    if (!impl_->create(shaderDir, model, height, width, scale, error)) {
        log::error(kComponent, error);
        impl_->release();
        return false;
    }
    impl_->ok = true;
    log::info(kComponent, std::format("{} planned {}", impl_->modelName, impl_->plan.summary));
    return true;
}

void RifeNet::shutdown() { impl_->release(); }
bool RifeNet::ready() const { return impl_->ok; }
uint32_t RifeNet::height() const { return impl_->plan.height; }
uint32_t RifeNet::width() const { return impl_->plan.width; }
const Plan& RifeNet::plan() const { return impl_->plan; }
const std::string& RifeNet::modelName() const { return impl_->modelName; }
VkBuffer RifeNet::inputBuffer() const { return impl_->ok ? impl_->input.buffer : VK_NULL_HANDLE; }
VkBuffer RifeNet::outputBuffer() const { return impl_->ok ? impl_->output.buffer : VK_NULL_HANDLE; }
bool RifeNet::record(const gfx::CommandFrame& frame) { return impl_->record(frame, 0, impl_->plan.steps.size()); }
void RifeNet::setEncoderReuse(EncoderReuse reuse) { impl_->reuse = reuse; }
void RifeNet::forgetUploads() { impl_->constantsUploaded = false; }
bool RifeNet::encoderReusable() const { return impl_->ok && impl_->plan.encoderReusable; }
bool RifeNet::recordSteps(const gfx::CommandFrame& frame, size_t begin, size_t end) { return impl_->record(frame, begin, end); }
size_t RifeNet::stepCount() const { return impl_->plan.steps.size(); }

void RifeNet::setProfiling(bool enabled)
{
    Impl& m = *impl_;
    m.profiling = enabled;
    if (!enabled || m.queries || !m.ok) return;
    m.queryCount = uint32_t(m.plan.steps.size() + 1);
    VkQueryPoolCreateInfo info{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    info.queryType = VK_QUERY_TYPE_TIMESTAMP;
    info.queryCount = m.queryCount;
    if (vkCreateQueryPool(m.context->device(), &info, nullptr, &m.queries) != VK_SUCCESS) {
        m.queries = VK_NULL_HANDLE;
        m.profiling = false;
    }
}

bool RifeNet::readTimings(std::vector<StepTiming>& kinds, double& totalMs)
{
    Impl& m = *impl_;
    kinds.clear();
    totalMs = 0;
    std::vector<uint64_t> stamps;
    if (!m.stamps(stamps)) return false;
    std::map<std::string, StepTiming> byKind;
    for (size_t i = 0; i < m.plan.steps.size(); ++i) {
        const auto& s = m.plan.steps[i];
        StepTiming& t = byKind[kindName(s.op)];
        t.kind = kindName(s.op);
        ++t.count;
        t.ms += double(stamps[i + 1] - stamps[i]) * m.timestampPeriodNs * 1e-6;
        t.macs += s.macs;
    }
    totalMs = double(stamps.back() - stamps.front()) * m.timestampPeriodNs * 1e-6;
    for (auto& [name, t] : byKind) kinds.push_back(t);
    std::sort(kinds.begin(), kinds.end(), [](const StepTiming& a, const StepTiming& b) { return a.ms > b.ms; });
    return true;
}

bool RifeNet::readStepTimings(std::vector<double>& stepMs)
{
    Impl& m = *impl_;
    stepMs.clear();
    std::vector<uint64_t> stamps;
    if (!m.stamps(stamps)) return false;
    // Timestamps that did not advance were not written by this run (never a real profile).
    if (stamps.size() < 2 || stamps.back() <= stamps.front()) return false;
    for (size_t i = 0; i + 1 < stamps.size(); ++i)
        stepMs.push_back(stamps[i + 1] >= stamps[i] ? double(stamps[i + 1] - stamps[i]) * m.timestampPeriodNs * 1e-6 : 0.0);
    return true;
}

bool RifeNet::pollStepTimings(std::vector<double>& stepMs)
{
    Impl& m = *impl_;
    std::vector<uint64_t> stamps;
    if (!m.stamps(stamps, false)) return false;
    stepMs.clear();
    // Timestamps that did not advance were not written by this run (never a real profile).
    if (stamps.size() < 2 || stamps.back() <= stamps.front()) return false;
    for (size_t i = 0; i + 1 < stamps.size(); ++i)
        stepMs.push_back(stamps[i + 1] >= stamps[i] ? double(stamps[i + 1] - stamps[i]) * m.timestampPeriodNs * 1e-6 : 0.0);
    return true;
}

std::filesystem::path locateRifeModel(const std::string& fileName)
{
    std::error_code ec;
    for (const auto& folder : beauty::modelFolders())
        for (const auto& candidate : {folder / fileName, folder / "rife" / fileName})
            if (std::filesystem::is_regular_file(candidate, ec)) return candidate;
    return {};
}

} // namespace veyra::lnx::fg
