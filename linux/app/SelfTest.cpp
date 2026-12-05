// GPU self-test and headless benchmark for the Linux path.
//
// --selftest  uploads synthetic 4:2:0 frames in each upload layout, runs the
//             real YuvToLinearRgb SPIR-V and compares every pixel against an
//             independent CPU evaluation of the same formulas. The readback
//             exists only here, never on the playback path.
// --bench     decodes a file and runs upload + conversion per frame without a
//             window, reporting decode and GPU throughput separately.

#include "app/SelfTest.h"
#include "app/BeautySelfTest.h"
#include "app/FgSelfTest.h"
#include "app/EffectSelfTest.h"

#include "common/Log.h"
#include "engine/YuvIngest.h"
#include "gfx/VulkanContext.h"
#include "media/VideoDecoder.h"

#include <chrono>
#include <cmath>
#include <cstring>
#include <format>
#include <vector>

namespace veyra::lnx::app {
namespace {

constexpr const char* kComponent = "selftest";

float halfToFloat(uint16_t h)
{
    const uint32_t sign = (h >> 15) & 1, exponent = (h >> 10) & 0x1F, mantissa = h & 0x3FF;
    float value;
    if (exponent == 0) value = std::ldexp(float(mantissa), -24);
    else if (exponent == 31) value = mantissa ? NAN : INFINITY;
    else value = std::ldexp(float(mantissa | 0x400), int(exponent) - 25);
    return sign ? -value : value;
}

float srgbDecode(float c) { return c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f); }
float saturate(float v) { return std::min(1.0f, std::max(0.0f, v)); }

struct Case {
    const char* name;
    uint32_t bytesPerSample;
    engine::YuvDepthClass depth;
    bool planar;
    uint32_t shift;          // planar deep formats are LSB aligned in memory
    pipeline::ColorRange range;
    pipeline::YuvMatrix matrix;
};

// CPU reference of YuvToRgb + the sRGB working decode the shader applies to
// desktop SDR (preserveSdrCodeValues, transfer code 1).
void reference(const Case& c, uint32_t yCode, uint32_t uCode, uint32_t vCode, float out[3])
{
    const bool limited = c.range == pipeline::ColorRange::Limited;
    double black, white, middle, span, maximum;
    switch (c.depth) {
    case engine::YuvDepthClass::Eight: black = 16; white = 235; middle = 128; span = 224; maximum = 255; break;
    case engine::YuvDepthClass::Ten: black = 64; white = 940; middle = 512; span = 896; maximum = 1023; break;
    default: black = 4096; white = 60160; middle = 32768; span = 57344; maximum = 65535; break;
    }
    const double yy = std::clamp(limited ? (yCode - black) / (white - black) : yCode / maximum, 0.0, 1.0);
    const double uu = (uCode - middle) / (limited ? span : maximum);
    const double vv = (vCode - middle) / (limited ? span : maximum);
    double r, g, b;
    if (c.matrix == pipeline::YuvMatrix::BT709) {
        r = yy + 1.5748 * vv; g = yy - 0.1873 * uu - 0.4681 * vv; b = yy + 1.8556 * uu;
    } else {
        r = yy + 1.402 * vv; g = yy - 0.3441 * uu - 0.7141 * vv; b = yy + 1.772 * uu;
    }
    out[0] = srgbDecode(saturate(float(r)));
    out[1] = srgbDecode(saturate(float(g)));
    out[2] = srgbDecode(saturate(float(b)));
}

bool runCase(gfx::VulkanContext& ctx, engine::YuvIngest& ingest, const Case& c, double& maxError)
{
    // Odd extent exercises the half-size chroma rounding and edge groups.
    const uint32_t w = 67, h = 37, cw = (w + 1) / 2, ch = (h + 1) / 2;
    const uint32_t bps = c.bytesPerSample;
    const uint32_t codeMax = c.depth == engine::YuvDepthClass::Eight ? 255 : c.depth == engine::YuvDepthClass::Ten ? 1023 : 65535;
    // Codes as the shader sees them (MSB-aligned for the 10-bit class).
    auto lumaCode = [&](uint32_t x, uint32_t y) { return (x * 37 + y * 101 + 13) % (codeMax + 1); };
    auto uCode = [&](uint32_t x, uint32_t y) { return (x * 53 + y * 29 + 7) % (codeMax + 1); };
    auto vCode = [&](uint32_t x, uint32_t y) { return (x * 17 + y * 71 + 91) % (codeMax + 1); };
    // In-memory sample for a shader code.
    const uint32_t memShift = c.depth == engine::YuvDepthClass::Ten ? 6 : 0;
    auto stored = [&](uint32_t code) -> uint32_t {
        if (c.planar && c.shift) return code << memShift >> c.shift; // LSB aligned in memory
        return code << memShift;
    };

    std::vector<uint8_t> luma(size_t(w) * h * bps), chroma(size_t(cw) * ch * 2 * bps), u(size_t(cw) * ch * bps), v(u.size());
    auto put = [&](std::vector<uint8_t>& plane, size_t index, uint32_t value) {
        if (bps == 1) plane[index] = uint8_t(value);
        else std::memcpy(&plane[index * 2], &value, 2);
    };
    for (uint32_t y = 0; y < h; ++y)
        for (uint32_t x = 0; x < w; ++x) put(luma, size_t(y) * w + x, stored(lumaCode(x, y)));
    for (uint32_t y = 0; y < ch; ++y)
        for (uint32_t x = 0; x < cw; ++x) {
            put(chroma, (size_t(y) * cw + x) * 2, stored(uCode(x, y)));
            put(chroma, (size_t(y) * cw + x) * 2 + 1, stored(vCode(x, y)));
            put(u, size_t(y) * cw + x, stored(uCode(x, y)));
            put(v, size_t(y) * cw + x, stored(vCode(x, y)));
        }

    engine::YuvPlanesView view;
    view.width = w;
    view.height = h;
    view.luma = luma.data();
    view.lumaStride = int(w * bps);
    if (c.planar) {
        view.u = u.data(); view.v = v.data();
        view.uStride = view.vStride = int(cw * bps);
    } else {
        view.chroma = chroma.data();
        view.chromaStride = int(cw * 2 * bps);
    }
    view.bytesPerSample = bps;
    view.leftShift = c.planar ? c.shift : 0;
    view.depth = c.depth;

    pipeline::ColorDescription color{};
    color.range = c.range;
    color.matrix = c.matrix;
    color.transfer = pipeline::TransferFunction::BT709;
    color.primaries = pipeline::ColorPrimaries::BT709;
    color.preserveSdrCodeValues = true;

    gfx::Image output;
    gfx::Buffer readback;
    if (!ctx.createImage2D(w, h, VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
            output, "selftest-out") ||
        !ctx.createBuffer(size_t(w) * h * 8, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, readback, "selftest-readback"))
        return false;
    gfx::CommandFrame frame;
    uint64_t value = 0;
    bool ok = ctx.beginFrame(frame) && ingest.record(frame, view, color, output);
    if (ok) {
        gfx::VulkanContext::transition(frame.cmd, output, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_2_COPY_BIT,
            VK_ACCESS_2_TRANSFER_READ_BIT);
        VkBufferImageCopy region{};
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageExtent = {w, h, 1};
        vkCmdCopyImageToBuffer(frame.cmd, output.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readback.buffer, 1, &region);
        ok = ctx.submitFrame(frame, VK_NULL_HANDLE, 0, VK_NULL_HANDLE, value) && ctx.waitValue(value);
    }
    maxError = 0;
    uint32_t worstX = 0, worstY = 0;
    if (ok) {
        const auto* px = static_cast<const uint16_t*>(readback.mapped);
        for (uint32_t y = 0; y < h; ++y)
            for (uint32_t x = 0; x < w; ++x) {
                float ref[3];
                reference(c, lumaCode(x, y), uCode(x / 2, y / 2), vCode(x / 2, y / 2), ref);
                for (int k = 0; k < 3; ++k) {
                    const double got = halfToFloat(px[(size_t(y) * w + x) * 4 + k]);
                    const double err = std::isfinite(got) ? std::abs(got - ref[k]) : 1e9;
                    if (err > maxError) { maxError = err; worstX = x; worstY = y; }
                }
                if (halfToFloat(px[(size_t(y) * w + x) * 4 + 3]) != 1.0f) maxError = 1e9;
            }
    }
    ctx.destroyImage(output);
    ctx.destroyBuffer(readback);
    // FP16 output: half an ulp at 1.0 is ~4.9e-4; allow the pow/exp2 ALU error on top.
    const bool pass = ok && maxError <= 2e-3;
    log::write(pass ? log::Level::Info : log::Level::Error, kComponent,
        std::format("{} {} maxError={:.6f} worst=({},{})", pass ? "PASS" : "FAIL", c.name, maxError, worstX, worstY));
    return pass;
}

} // namespace

int runSelfTest(const std::string& shaderDir, bool validation)
{
    gfx::VulkanContext ctx;
    gfx::ContextDesc desc;
    desc.validation = validation;
    std::string error;
    if (!ctx.initialize(desc, error)) return 2;
    engine::YuvIngest ingest;
    if (!ingest.create(ctx, shaderDir, error)) {
        log::error(kComponent, error);
        return 2;
    }
    using CR = pipeline::ColorRange;
    using YM = pipeline::YuvMatrix;
    const Case cases[] = {
        {"nv12-limited-bt709", 1, engine::YuvDepthClass::Eight, false, 0, CR::Limited, YM::BT709},
        {"nv12-full-bt601", 1, engine::YuvDepthClass::Eight, false, 0, CR::Full, YM::BT601},
        {"yuv420p-limited-bt709", 1, engine::YuvDepthClass::Eight, true, 0, CR::Limited, YM::BT709},
        {"p010-limited-bt709", 2, engine::YuvDepthClass::Ten, false, 0, CR::Limited, YM::BT709},
        {"yuv420p10-full-bt601", 2, engine::YuvDepthClass::Ten, true, 6, CR::Full, YM::BT601},
        {"p016-limited-bt709", 2, engine::YuvDepthClass::Sixteen, false, 0, CR::Limited, YM::BT709},
    };
    int failures = 0;
    for (const Case& c : cases) {
        double maxError = 0;
        if (!runCase(ctx, ingest, c, maxError)) ++failures;
    }
    ingest.destroy();
    log::write(failures ? log::Level::Error : log::Level::Info, kComponent,
        std::format("{} of {} cases passed on {}", std::size(cases) - failures, std::size(cases), ctx.adapter().name));
    const int effectFailures = runEffectSelfTests(ctx, shaderDir);
    const int beautyFailures = runBeautySelfTests(ctx, shaderDir);
    const int fgFailures = runFgSelfTests(ctx, shaderDir, true);
    return failures || effectFailures || beautyFailures || fgFailures ? 1 : 0;
}

int runBench(const std::string& shaderDir, const std::string& path, uint64_t maxFrames, bool validation)
{
    media::VideoDecoder decoder;
    std::string error;
    if (!decoder.open(path, error)) {
        log::error(kComponent, error);
        return 2;
    }
    gfx::VulkanContext ctx;
    gfx::ContextDesc desc;
    desc.validation = validation;
    if (!ctx.initialize(desc, error)) return 2;
    engine::YuvIngest ingest;
    if (!ingest.create(ctx, shaderDir, error)) {
        log::error(kComponent, error);
        return 2;
    }
    gfx::Image output;
    using clock = std::chrono::steady_clock;
    double decodeSeconds = 0, recordSeconds = 0;
    uint64_t frames = 0, lastValue = 0;
    const auto start = clock::now();
    while (frames < maxFrames) {
        media::DecodedFrame decoded;
        const auto t0 = clock::now();
        const auto r = decoder.next(decoded);
        decodeSeconds += std::chrono::duration<double>(clock::now() - t0).count();
        if (r == media::VideoDecoder::Result::End) break;
        if (r == media::VideoDecoder::Result::Error) return 1;
        engine::YuvPlanesView view;
        if (!engine::describeFrame(*decoded.frame, view)) {
            log::error(kComponent, "unsupported frame layout");
            return 1;
        }
        if (!output.valid() || output.width != view.width || output.height != view.height) {
            ctx.waitIdle();
            ctx.destroyImage(output);
            if (!ctx.createImage2D(view.width, view.height, VK_FORMAT_R16G16B16A16_SFLOAT,
                    VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, output, "bench-out"))
                return 1;
        }
        const auto t1 = clock::now();
        gfx::CommandFrame frame;
        if (!ctx.beginFrame(frame) || !ingest.record(frame, view, decoded.color, output) ||
            !ctx.submitFrame(frame, VK_NULL_HANDLE, 0, VK_NULL_HANDLE, lastValue))
            return 1;
        recordSeconds += std::chrono::duration<double>(clock::now() - t1).count();
        ++frames;
    }
    if (lastValue) ctx.waitValue(lastValue);
    const double wall = std::chrono::duration<double>(clock::now() - start).count();
    log::info(kComponent, std::format("bench {} frames wall={:.2f}s ({:.1f} fps) decode={:.2f}s upload+record={:.2f}s "
        "({:.2f} ms/frame) on {}", frames, wall, frames / std::max(wall, 1e-9), decodeSeconds, recordSeconds,
        frames ? recordSeconds * 1000 / frames : 0.0, ctx.adapter().name));
    ctx.waitIdle();
    ctx.destroyImage(output);
    ingest.destroy();
    return frames ? 0 : 1;
}

} // namespace veyra::lnx::app
