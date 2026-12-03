// GPU self-test of the ported effect passes (part of --selftest).
//
// Each case uploads a synthetic RGBA16F linear frame, records the real
// EffectChain (the SPIR-V of the Windows shaders) and reads the result back
// (test only). Checks are properties that hold for the algorithms
// themselves, so they do not restate the shaders:
//   - exposure +1 stop is an exact x2 gain (ColorGradePass exposure-only path);
//   - a flat frame is a fixed point of denoise, every AA method, the colour
//     detail pass and NIS scaling (no edge, no detail, no ringing);
//   - a contrast grade on a ramp stays finite and monotonic;
//   - denoise lowers the variance of a noisy flat frame;
//   - AA changes pixels next to a hard edge only, within the edge's range;
//   - NIS produces the requested extent;
//   - a .cube LUT: identity grid at 100% equals 0% (same grade path), a
//     red/blue swap grid swaps the channels, an unresolvable name is dropped.

#include "app/EffectSelfTest.h"

#include "common/Log.h"
#include "beauty/ModelPaths.h"
#include "engine/EffectChain.h"

#include <cmath>
#include <cstring>
#include <format>
#include <functional>
#include <random>
#include <vector>

namespace veyra::lnx::app {
namespace {

constexpr const char* kComponent = "selftest";

uint16_t floatToHalf(float f)
{
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000;
    int32_t exponent = int32_t((x >> 23) & 0xFF) - 127 + 15;
    uint32_t mantissa = x & 0x7FFFFF;
    if (exponent <= 0) return uint16_t(sign); // the tests use no denormals
    if (exponent >= 31) return uint16_t(sign | 0x7C00);
    // Round to nearest even.
    uint32_t half = sign | (uint32_t(exponent) << 10) | (mantissa >> 13);
    const uint32_t rest = mantissa & 0x1FFF;
    if (rest > 0x1000 || (rest == 0x1000 && (half & 1))) ++half;
    return uint16_t(half);
}

float halfToFloat(uint16_t h)
{
    const uint32_t sign = (h >> 15) & 1, exponent = (h >> 10) & 0x1F, mantissa = h & 0x3FF;
    float v;
    if (exponent == 0) v = std::ldexp(float(mantissa), -24);
    else if (exponent == 31) v = mantissa ? NAN : INFINITY;
    else v = std::ldexp(float(mantissa | 0x400), int(exponent) - 25);
    return sign ? -v : v;
}

struct Picture {
    uint32_t w = 0, h = 0;
    std::vector<float> rgba; // linear, 4 floats per pixel
    float* at(uint32_t x, uint32_t y) { return &rgba[(size_t(y) * w + x) * 4]; }
    const float* at(uint32_t x, uint32_t y) const { return &rgba[(size_t(y) * w + x) * 4]; }
};

Picture make(uint32_t w, uint32_t h, const std::function<void(uint32_t, uint32_t, float*)>& fill)
{
    Picture p{w, h, std::vector<float>(size_t(w) * h * 4)};
    for (uint32_t y = 0; y < h; ++y)
        for (uint32_t x = 0; x < w; ++x) {
            float* px = p.at(x, y);
            fill(x, y, px);
            px[3] = 1.0f;
        }
    // What the GPU actually sees: FP16-rounded input.
    for (float& v : p.rgba) v = halfToFloat(floatToHalf(v));
    return p;
}

// Runs the chain `frames` times on `input` and reads the last result back.
bool runChain(gfx::VulkanContext& ctx, engine::EffectChain& chain, const Picture& input, uint32_t outW, uint32_t outH,
    int frames, Picture& out)
{
    gfx::Image source;
    gfx::Buffer upload, readback;
    const size_t inBytes = size_t(input.w) * input.h * 8;
    bool ok = ctx.createImage2D(input.w, input.h, VK_FORMAT_R16G16B16A16_SFLOAT,
                  VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                      VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                  source, "fx-source") &&
              ctx.createBuffer(inBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true, upload, "fx-upload");
    if (ok) {
        auto* dst = static_cast<uint16_t*>(upload.mapped);
        for (size_t i = 0; i < input.rgba.size(); ++i) dst[i] = floatToHalf(input.rgba[i]);
    }
    gfx::Image* result = nullptr;
    for (int f = 0; ok && f < frames; ++f) {
        gfx::CommandFrame frame;
        uint64_t value = 0;
        ok = ctx.beginFrame(frame);
        if (!ok) break;
        gfx::VulkanContext::transition(frame.cmd, source, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_COPY_BIT,
            VK_ACCESS_2_TRANSFER_WRITE_BIT);
        VkBufferImageCopy region{};
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageExtent = {input.w, input.h, 1};
        vkCmdCopyBufferToImage(frame.cmd, upload.buffer, source.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
        result = chain.record(frame, source, outW, outH, f == 0);
        ok = result != nullptr;
        if (ok && f + 1 == frames) {
            ok = ctx.createBuffer(size_t(result->width) * result->height * 8, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true,
                readback, "fx-readback");
            if (ok) {
                gfx::VulkanContext::transition(frame.cmd, *result, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
                region.imageExtent = {result->width, result->height, 1};
                vkCmdCopyImageToBuffer(frame.cmd, result->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readback.buffer, 1,
                    &region);
            }
        }
        ok = ctx.submitFrame(frame, VK_NULL_HANDLE, 0, VK_NULL_HANDLE, value) && ok && ctx.waitValue(value);
    }
    if (ok) {
        out = Picture{result->width, result->height, std::vector<float>(size_t(result->width) * result->height * 4)};
        const auto* px = static_cast<const uint16_t*>(readback.mapped);
        for (size_t i = 0; i < out.rgba.size(); ++i) out.rgba[i] = halfToFloat(px[i]);
    }
    ctx.waitIdle();
    ctx.destroyBuffer(readback);
    ctx.destroyBuffer(upload);
    ctx.destroyImage(source);
    return ok;
}

double maxDiff(const Picture& a, const Picture& b)
{
    if (a.w != b.w || a.h != b.h) return 1e9;
    double m = 0;
    for (size_t i = 0; i < a.rgba.size(); ++i) {
        const double d = std::isfinite(b.rgba[i]) ? std::abs(double(a.rgba[i]) - b.rgba[i]) : 1e9;
        m = std::max(m, d);
    }
    return m;
}

double lumaVariance(const Picture& p)
{
    double sum = 0, sq = 0;
    const size_t n = size_t(p.w) * p.h;
    for (size_t i = 0; i < n; ++i) {
        const double y = 0.2126 * p.rgba[i * 4] + 0.7152 * p.rgba[i * 4 + 1] + 0.0722 * p.rgba[i * 4 + 2];
        sum += y;
        sq += y * y;
    }
    return sq / n - (sum / n) * (sum / n);
}

} // namespace

int runEffectSelfTests(gfx::VulkanContext& ctx, const std::string& shaderDir)
{
    engine::EffectChain chain;
    std::string error;
    if (!chain.create(ctx, shaderDir, error)) {
        log::error(kComponent, error);
        return 1;
    }
    const Picture flat = make(67, 37, [](uint32_t, uint32_t, float* p) { p[0] = 0.30f; p[1] = 0.52f; p[2] = 0.21f; });
    const Picture ramp = make(96, 8, [](uint32_t x, uint32_t, float* p) { p[0] = p[1] = p[2] = float(x) / 95.0f; });
    const Picture edge = make(64, 64, [](uint32_t x, uint32_t y, float* p) {
        // Shallow staircase edge: the aliasing all three AA methods target.
        const float v = (float(y) > 0.35f * float(x) + 10.0f) ? 0.9f : 0.05f;
        p[0] = p[1] = p[2] = v;
    });
    std::mt19937 rng(7);
    // VideoDenoise is edge-preserving with a luma range sigma of 0.006 + 0.03 * L
    // (~0.017 at L = 0.35): it targets compression noise below that, not grain.
    std::normal_distribution<float> noise(0.0f, 0.008f);
    const Picture noisy = make(64, 64, [&](uint32_t, uint32_t, float* p) {
        const float n = noise(rng);
        p[0] = 0.35f + n; p[1] = 0.35f + n; p[2] = 0.35f + n;
    });

    int failures = 0, total = 0;
    auto report = [&](const std::string& name, bool pass, const std::string& detail) {
        ++total;
        if (!pass) ++failures;
        log::write(pass ? log::Level::Info : log::Level::Error, kComponent,
            std::format("{} effect/{} {}", pass ? "PASS" : "FAIL", name, detail));
    };
    auto withSettings = [&](const std::function<void(engine::EffectSettings&)>& edit) {
        engine::EffectSettings s;
        edit(s);
        return chain.setSettings(s);
    };
    using veyra::engine::AntiAliasMethod;
    Picture out;

    // Exposure +1 stop: exact gain of 2 in linear light.
    if (withSettings([](auto& s) { s.color.enabled = true; s.color.exposure = 1.0f; }) &&
        runChain(ctx, chain, ramp, 0, 0, 1, out)) {
        Picture expect = ramp;
        for (size_t i = 0; i < expect.rgba.size(); ++i)
            if (i % 4 != 3) expect.rgba[i] = halfToFloat(floatToHalf(expect.rgba[i] * 2.0f));
        const double d = maxDiff(expect, out);
        report("grade-exposure+1", d <= 1e-6, std::format("maxError={:.2e}", d));
    } else report("grade-exposure+1", false, "dispatch failed");

    // Contrast on a ramp: finite and monotonic, and actually different.
    if (withSettings([](auto& s) { s.color.enabled = true; s.color.contrast = 40.0f; }) &&
        runChain(ctx, chain, ramp, 0, 0, 1, out)) {
        bool monotonic = true, finite = true;
        for (uint32_t x = 1; x < out.w; ++x)
            for (int k = 0; k < 3; ++k) {
                finite = finite && std::isfinite(out.at(x, 4)[k]);
                monotonic = monotonic && out.at(x, 4)[k] + 1e-4f >= out.at(x - 1, 4)[k];
            }
        const double d = maxDiff(ramp, out);
        report("grade-contrast", finite && monotonic && d > 1e-3,
            std::format("finite={} monotonic={} change={:.3f}", finite, monotonic, d));
    } else report("grade-contrast", false, "dispatch failed");

    // Texture / clarity / dehaze on a flat frame: no local detail to change.
    if (withSettings([](auto& s) { s.color.enabled = true; s.color.clarity = 60.0f; s.color.texture = 60.0f; }) &&
        runChain(ctx, chain, flat, 0, 0, 1, out)) {
        const double d = maxDiff(flat, out);
        report("grade-detail-flat", d <= 2e-3, std::format("maxError={:.2e}", d));
    } else report("grade-detail-flat", false, "dispatch failed");

    if (withSettings([](auto& s) { s.denoiseEnabled = true; s.denoise.luma = 0.8f; s.denoise.chroma = 0.8f; }) &&
        runChain(ctx, chain, flat, 0, 0, 1, out)) {
        const double d = maxDiff(flat, out);
        report("denoise-flat", d <= 1e-3, std::format("maxError={:.2e}", d));
        if (runChain(ctx, chain, noisy, 0, 0, 1, out)) {
            const double before = lumaVariance(noisy), after = lumaVariance(out);
            report("denoise-variance", after < 0.5 * before, std::format("variance {:.2e} -> {:.2e}", before, after));
        } else report("denoise-variance", false, "dispatch failed");
    } else report("denoise-flat", false, "dispatch failed");

    struct AaCase { const char* name; AntiAliasMethod method; uint8_t quality; bool temporal; int frames; };
    const AaCase aaCases[] = {
        {"fxaa-high", AntiAliasMethod::Fxaa, 1, false, 1},
        {"smaa-high", AntiAliasMethod::Smaa, 2, false, 1},
        {"smaa-low", AntiAliasMethod::Smaa, 0, false, 1},
        {"smaa-t2x", AntiAliasMethod::Smaa, 2, true, 3},
        {"mlaa", AntiAliasMethod::Mlaa, 0, false, 1},
    };
    for (const AaCase& c : aaCases) {
        const bool configured = withSettings([&](auto& s) {
            s.antiAlias.enabled = true;
            s.antiAlias.method = c.method;
            s.antiAlias.quality = c.quality;
            if (c.temporal) s.antiAlias.temporal = veyra::engine::AntiAliasTemporal::T2x;
        });
        if (!configured || !runChain(ctx, chain, flat, 0, 0, c.frames, out)) {
            report(std::string(c.name) + "-flat", false, "dispatch failed");
            continue;
        }
        const double d = maxDiff(flat, out);
        report(std::string(c.name) + "-flat", d <= 1e-3, std::format("maxError={:.2e}", d));
        if (!runChain(ctx, chain, edge, 0, 0, c.frames, out)) {
            report(std::string(c.name) + "-edge", false, "dispatch failed");
            continue;
        }
        // Pixels changed only near the edge, values inside the edge's range.
        uint32_t changed = 0, farChanged = 0;
        bool inRange = true;
        for (uint32_t y = 0; y < edge.h; ++y)
            for (uint32_t x = 0; x < edge.w; ++x) {
                const float a = edge.at(x, y)[1], b = out.at(x, y)[1];
                inRange = inRange && std::isfinite(b) && b >= 0.05f - 1e-3f && b <= 0.9f + 1e-3f;
                if (std::abs(a - b) > 1e-3f) {
                    ++changed;
                    const float distance = std::abs(float(y) - (0.35f * float(x) + 10.0f)) / std::sqrt(1.0f + 0.35f * 0.35f);
                    if (distance > 6.0f) ++farChanged;
                }
            }
        report(std::string(c.name) + "-edge", changed > 0 && farChanged == 0 && inRange,
            std::format("changed={} farFromEdge={} inRange={}", changed, farChanged, inRange));
    }

    // 3D LUT (t11). Grids are served by an in-memory resolver.
    {
        const int n = 17;
        auto grid = [n](bool swap) {
            veyra::engine::ColorLutData lut;
            lut.size = n;
            lut.rgb.resize(size_t(n) * n * n * 3);
            for (int b = 0; b < n; ++b)
                for (int g = 0; g < n; ++g)
                    for (int r = 0; r < n; ++r) {
                        const size_t i = (size_t(b) * n * n + size_t(g) * n + r) * 3;
                        const float rv = float(r) / (n - 1), gv = float(g) / (n - 1), bv = float(b) / (n - 1);
                        lut.rgb[i] = swap ? bv : rv;
                        lut.rgb[i + 1] = gv;
                        lut.rgb[i + 2] = swap ? rv : bv;
                    }
            return lut;
        };
        chain.setLutResolver([&](const std::wstring& name, veyra::engine::ColorLutData& out) {
            if (name == L"identity.cube") out = grid(false);
            else if (name == L"swap.cube") out = grid(true);
            else return false;
            return true;
        });
        const Picture colours = make(48, 4, [](uint32_t x, uint32_t, float* p) {
            const float t = float(x) / 47.0f;
            p[0] = 0.05f + 0.8f * t; p[1] = 0.4f; p[2] = 0.85f - 0.7f * t;
        });
        auto lutRun = [&](const wchar_t* name, float strength, Picture& result) {
            chain.invalidateLut();
            return withSettings([&](auto& s) {
                s.color.enabled = true;
                s.color.setLutName(name);
                s.color.lutStrength = strength;
                s.color.lutInputSpace = veyra::engine::ColorSettings::kLutInputSrgb;
            }) && runChain(ctx, chain, colours, 0, 0, 1, result);
        };
        Picture zero, identity, swapped;
        const bool ran = lutRun(L"identity.cube", 0, zero) && lutRun(L"identity.cube", 100, identity) &&
                         chain.lutSize() == n && lutRun(L"swap.cube", 100, swapped);
        if (ran) {
            const double d = maxDiff(zero, identity);
            report("lut-identity", d <= 2e-3, std::format("maxError={:.2e}", d));
            Picture expect = zero;
            for (size_t i = 0; i + 3 < expect.rgba.size(); i += 4) std::swap(expect.rgba[i], expect.rgba[i + 2]);
            const double s = maxDiff(expect, swapped);
            report("lut-swap", s <= 4e-3, std::format("maxError={:.2e}", s));
        } else report("lut-identity", false, "dispatch failed");
        chain.invalidateLut();
        if (withSettings([](auto& s) { s.color.enabled = true; s.color.setLutName(L"missing.cube"); }) &&
            runChain(ctx, chain, colours, 0, 0, 1, out)) {
            const double d = maxDiff(colours, out);
            report("lut-missing-dropped", chain.lutSize() == 0 && d == 0.0, std::format("lutSize={} maxError={:.2e}", chain.lutSize(), d));
        } else report("lut-missing-dropped", false, "dispatch failed");
        chain.setLutResolver({});
    }

    // Beauty (needs the face model): without faces, the face-only stage leaves every pixel
    // alone; with scope "all skin" the smoothing runs through the indirect region path and
    // lowers the variance of a noisy skin-coloured frame.
    if (!beauty::locateFaceModel().empty()) {
        std::normal_distribution<float> skinNoise(0.0f, 0.02f);
        // 540 rows: the radius is in 1080p pixels, so a tiny frame would blur under one pixel.
        const Picture skin = make(256, 540, [&](uint32_t, uint32_t, float* p) {
            const float n = skinNoise(rng);
            p[0] = 0.62f + n; p[1] = 0.42f + n * 0.8f; p[2] = 0.32f + n * 0.7f;
        });
        if (withSettings([](auto& s) { s.beauty.enabled = true; s.beauty.restore = true; s.beauty.smooth = true; }) &&
            runChain(ctx, chain, skin, 0, 0, 2, out)) {
            const double d = maxDiff(skin, out);
            report("beauty-no-faces", d == 0.0, std::format("maxError={:.2e} faces={}", d, chain.beautyFaceCount()));
        } else report("beauty-no-faces", false, "dispatch failed: " + chain.beautyNotice());
        if (withSettings([](auto& s) {
                s.beauty.enabled = true; s.beauty.smooth = true; s.beauty.smoothAmount = 1.0f; s.beauty.detail = 0.0f; s.beauty.radius = 8.0f;
                s.beauty.texture = 0.0f; s.beauty.scope = veyra::engine::BeautyScope::AllSkin;
            }) && runChain(ctx, chain, skin, 0, 0, 1, out)) {
            const double before = lumaVariance(skin), after = lumaVariance(out);
            bool finite = true;
            for (float v : out.rgba) finite = finite && std::isfinite(v);
            report("beauty-all-skin-smooth", finite && after < 0.5 * before, std::format("variance {:.2e} -> {:.2e}", before, after));
        } else report("beauty-all-skin-smooth", false, "dispatch failed");
    } else {
        log::warn(kComponent, "SKIP effect/beauty: face model not installed");
    }

    // NIS 67x37 -> 120x70 (1.8x): requested extent, flat stays flat.
    if (withSettings([](auto& s) { s.upscaler = engine::Upscaler::Nis; s.nisSharpness = 0.5f; }) &&
        runChain(ctx, chain, flat, 120, 70, 1, out)) {
        Picture expect = make(120, 70, [](uint32_t, uint32_t, float* p) { p[0] = 0.30f; p[1] = 0.52f; p[2] = 0.21f; });
        double d = 0;
        for (uint32_t y = 0; y < std::min(out.h, expect.h); ++y)
            for (uint32_t x = 0; x < std::min(out.w, expect.w); ++x)
                for (int k = 0; k < 3; ++k) d = std::max(d, double(std::abs(out.at(x, y)[k] - expect.at(x, y)[k])));
        const bool sized = out.w == 120 && out.h == 70;
        report("nis-1.8x-flat", sized && d <= 3e-3, std::format("extent={}x{} maxError={:.2e}", out.w, out.h, d));
    } else report("nis-1.8x-flat", false, "dispatch failed");
    // NIS 4x enlargement goes through the ScaleBlit prepare stage first.
    if (withSettings([](auto& s) { s.upscaler = engine::Upscaler::Nis; }) && runChain(ctx, chain, flat, 268, 148, 1, out)) {
        report("nis-4x-extent", out.w == 268 && out.h == 148, std::format("extent={}x{}", out.w, out.h));
    } else report("nis-4x-extent", false, "dispatch failed");

    chain.destroy();
    log::write(failures ? log::Level::Error : log::Level::Info, kComponent,
        std::format("effects: {} of {} checks passed", total - failures, total));
    return failures;
}

} // namespace veyra::lnx::app
