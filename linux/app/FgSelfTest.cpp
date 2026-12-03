// SPDX-License-Identifier: GPL-3.0-only
// Frame generation self-test: the RIFE network on Vulkan (fg/RifeVk) against
// the CPU evaluation of the same ONNX file (fg/OnnxEval, itself checked against
// ONNX Runtime by tools/rife_models/check_cpu_eval.py), then a timed run at
// 1920x1088. Skipped (0 failures) when no RIFE model is installed.
#include "app/FgSelfTest.h"

#include "common/Log.h"
#include "fg/OnnxEval.h"
#include "fg/RifeScale.h"
#include "fg/RifeVk.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <format>

namespace veyra::lnx::app {
namespace {

constexpr const char* kComponent = "selftest";
const char* const kModels[] = {"rife_v4.26.onnx", "rife_v4.22_lite.onnx"};

// Two pictures of a smooth pattern, the second shifted by (5, 3) pixels, and timestep 0.5:
// the same input as tools/rife_models/check_cpu_eval.py.
// The input of a pair of pattern pictures shifted by (dx0, dy0) and (dx1, dy1), at timestep t.
std::vector<float> patternPair(uint32_t h, uint32_t w, float dx0, float dy0, float dx1, float dy1, float t)
{
    std::vector<float> v(size_t(7) * h * w);
    const size_t plane = size_t(h) * w;
    for (uint32_t y = 0; y < h; ++y)
        for (uint32_t x = 0; x < w; ++x) {
            for (int p = 0; p < 2; ++p) {
                const float u = (float(x) - (p ? dx1 : dx0)) / float(w), s = (float(y) - (p ? dy1 : dy0)) / float(h);
                const size_t base = size_t(p) * 3 * plane + size_t(y) * w + x;
                v[base] = 0.5f + 0.4f * std::sin(6.0f * u + 3.0f * s);
                v[base + plane] = 0.5f + 0.4f * std::cos(5.0f * s - 2.0f * u);
                v[base + 2 * plane] = 0.5f + 0.4f * std::sin(9.0f * u * s + 1.0f);
            }
            v[6 * plane + size_t(y) * w + x] = t;
        }
    return v;
}

std::vector<float> syntheticPair(uint32_t h, uint32_t w)
{
    std::vector<float> v(size_t(7) * h * w);
    const size_t plane = size_t(h) * w;
    for (uint32_t y = 0; y < h; ++y)
        for (uint32_t x = 0; x < w; ++x) {
            for (int p = 0; p < 2; ++p) {
                const float u = (float(x) - (p ? 5.0f : 0.0f)) / float(w), t = (float(y) - (p ? 3.0f : 0.0f)) / float(h);
                const size_t base = size_t(p) * 3 * plane + size_t(y) * w + x;
                v[base] = 0.5f + 0.4f * std::sin(6.0f * u + 3.0f * t);
                v[base + plane] = 0.5f + 0.4f * std::cos(5.0f * t - 2.0f * u);
                v[base + 2 * plane] = 0.5f + 0.4f * std::sin(9.0f * u * t + 1.0f);
            }
            v[6 * plane + size_t(y) * w + x] = 0.5f;
        }
    return v;
}

void transferBarrier(VkCommandBuffer cmd)
{
    VkMemoryBarrier2 b{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    b.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    b.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
    b.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    b.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT;
    VkDependencyInfo d{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    d.memoryBarrierCount = 1;
    d.pMemoryBarriers = &b;
    vkCmdPipelineBarrier2(cmd, &d);
}

bool submitAndWait(gfx::VulkanContext& ctx, gfx::CommandFrame& frame)
{
    uint64_t value = 0;
    return ctx.submitFrame(frame, VK_NULL_HANDLE, 0, VK_NULL_HANDLE, value) && ctx.waitValue(value);
}

// Uploads `input`, runs the network `runs` times, reads the output back (empty on failure).
std::vector<float> runGpu(gfx::VulkanContext& ctx, fg::RifeNet& net, const std::vector<float>& input, int runs)
{
    const VkDeviceSize inBytes = VkDeviceSize(input.size()) * 4;
    const VkDeviceSize outBytes = VkDeviceSize(3) * net.height() * net.width() * 4;
    gfx::Buffer up, down;
    std::vector<float> result;
    if (!ctx.createBuffer(inBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true, up, "fg-test-in") ||
        !ctx.createBuffer(outBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, down, "fg-test-out")) {
        ctx.destroyBuffer(up);
        return result;
    }
    std::memcpy(up.mapped, input.data(), inBytes);
    bool ok = true;
    for (int r = 0; r < runs && ok; ++r) {
        gfx::CommandFrame frame;
        ok = ctx.beginFrame(frame);
        if (!ok) break;
        if (r == 0) {
            const VkBufferCopy c{0, 0, inBytes};
            vkCmdCopyBuffer(frame.cmd, up.buffer, net.inputBuffer(), 1, &c);
            transferBarrier(frame.cmd);
        }
        ok = net.record(frame);
        if (r == runs - 1) {
            const VkBufferCopy c{0, 0, outBytes};
            vkCmdCopyBuffer(frame.cmd, net.outputBuffer(), down.buffer, 1, &c);
        }
        ok = submitAndWait(ctx, frame) && ok;
    }
    if (ok) {
        result.resize(size_t(outBytes / 4));
        std::memcpy(result.data(), down.mapped, outBytes);
    }
    ctx.destroyBuffer(up);
    ctx.destroyBuffer(down);
    return result;
}

bool checkModel(gfx::VulkanContext& ctx, const std::string& shaderDir, const std::filesystem::path& path, float scale)
{
    const std::string name = path.stem().string() + (scale != 1.0f ? std::format("-scale{}", scale) : std::string());
    constexpr uint32_t h = 256, w = 512; // large enough for the sub-pixel deconvolution path
    std::string error;
    std::vector<uint8_t> bytes;
    ::veyra::beauty::OnnxModel model;
    if (!::veyra::beauty::readFileBytes(path, bytes, error) || !::veyra::beauty::parseOnnx(bytes, model, error)) {
        log::error(kComponent, std::format("FAIL fg-{} model: {}", name, error));
        return false;
    }
    const auto input = syntheticPair(h, w);
    std::unordered_map<std::string, fg::CpuTensor> feeds, values;
    fg::CpuTensor x = fg::CpuTensor::floats({1, 7, h, w});
    x.f = input;
    feeds[model.inputs[0].name] = std::move(x);
    if (!fg::applyRifeScale(model, scale, error) || !fg::evalGraph(model, feeds, values, error)) {
        log::error(kComponent, std::format("FAIL fg-{} cpu reference: {}", name, error));
        return false;
    }
    const auto& ref = values.at(model.outputs[0].name).f;

    fg::RifeNet net;
    if (!net.initialize(ctx, shaderDir, path, h, w, error, scale)) {
        log::error(kComponent, std::format("FAIL fg-{} plan: {}", name, error));
        return false;
    }
    const auto out = runGpu(ctx, net, input, 1);
    if (out.size() != ref.size()) {
        log::error(kComponent, std::format("FAIL fg-{} gpu run", name));
        return false;
    }
    double maxError = 0, sum = 0;
    for (size_t i = 0; i < out.size(); ++i) {
        const double e = std::abs(double(out[i]) - ref[i]);
        maxError = std::isfinite(e) ? std::max(maxError, e) : 1e9;
        sum += e;
    }
    bool pass = maxError < 2e-3;
    log::write(pass ? log::Level::Info : log::Level::Error, kComponent,
        std::format("{} fg-{} {}x{} vs CPU reference: max |diff| {:.3g}, mean {:.3g}", pass ? "PASS" : "FAIL", name, w, h,
            maxError, sum / double(out.size())));
    if (net.encoderReusable()) {
        // Encoder reuse must give exactly what a full run gives: (A, B), then (B, C) with the
        // features of B carried over, then (B, C) at another timestep with all features kept.
        const auto ab = patternPair(h, w, 0, 0, 5, 3, 0.5f), bc = patternPair(h, w, 5, 3, 11, 7, 0.5f), bc2 = patternPair(h, w, 5, 3, 11, 7, 0.25f);
        net.setEncoderReuse(fg::EncoderReuse::None);
        runGpu(ctx, net, ab, 1);
        net.setEncoderReuse(fg::EncoderReuse::Shift);
        const auto shifted = runGpu(ctx, net, bc, 1);
        net.setEncoderReuse(fg::EncoderReuse::Same);
        const auto same = runGpu(ctx, net, bc2, 1);
        net.setEncoderReuse(fg::EncoderReuse::None);
        const auto fullBc = runGpu(ctx, net, bc, 1), fullBc2 = runGpu(ctx, net, bc2, 1);
        double shiftError = shifted.size() == fullBc.size() ? 0.0 : 1e9, sameError = same.size() == fullBc2.size() ? 0.0 : 1e9;
        for (size_t i = 0; i < shifted.size() && i < fullBc.size(); ++i) shiftError = std::max(shiftError, double(std::abs(shifted[i] - fullBc[i])));
        for (size_t i = 0; i < same.size() && i < fullBc2.size(); ++i) sameError = std::max(sameError, double(std::abs(same[i] - fullBc2[i])));
        const bool reusePass = shiftError == 0.0 && sameError == 0.0 && !fullBc.empty();
        log::write(reusePass ? log::Level::Info : log::Level::Error, kComponent,
            std::format("{} fg-{} encoder reuse: shift max |diff| {:.3g}, same {:.3g} (against full runs)", reusePass ? "PASS" : "FAIL", name,
                shiftError, sameError));
        pass = pass && reusePass;
    }
    net.shutdown();
    return pass;
}

void benchModel(gfx::VulkanContext& ctx, const std::string& shaderDir, const std::filesystem::path& path, float scale)
{
    const uint32_t h = scale < 1.0f ? 1152 : 1088, w = 1920;
    fg::RifeNet net;
    std::string error;
    const auto planStart = std::chrono::steady_clock::now();
    if (!net.initialize(ctx, shaderDir, path, h, w, error, scale)) {
        log::warn(kComponent, std::format("fg bench {}: {}", path.stem().string(), error));
        return;
    }
    const double planMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - planStart).count();
    const auto input = syntheticPair(h, w);
    // Per-kind detail from one profiled run.
    std::vector<fg::StepTiming> kinds;
    double profiled = 0;
    net.setProfiling(true);
    if (runGpu(ctx, net, input, 2).empty() || !net.readTimings(kinds, profiled)) {
        log::warn(kComponent, std::format("fg bench {}: run failed", net.modelName()));
        return;
    }
    std::vector<double> steps;
    net.readStepTimings(steps);
    net.setProfiling(false);
    // Totals: runs recorded back to back in one submission (an idle GPU lowers its clocks
    // between submissions), timestamps around each; the fastest per encoder reuse mode.
    double total = 1e9, shift = 1e9, same = 1e9;
    {
        constexpr int kRounds = 5;
        const fg::EncoderReuse modes[3] = {fg::EncoderReuse::None, fg::EncoderReuse::Shift, fg::EncoderReuse::Same};
        VkQueryPool pool = VK_NULL_HANDLE;
        VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qi.queryCount = kRounds * 3 * 2;
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(ctx.physicalDevice(), &props);
        gfx::CommandFrame frame;
        if (vkCreateQueryPool(ctx.device(), &qi, nullptr, &pool) == VK_SUCCESS && ctx.beginFrame(frame)) {
            vkCmdResetQueryPool(frame.cmd, pool, 0, qi.queryCount);
            bool ok = true;
            for (int r = 0; r < kRounds && ok; ++r)
                for (int m = 0; m < 3 && ok; ++m) {
                    net.setEncoderReuse(modes[m]);
                    const uint32_t q = uint32_t((r * 3 + m) * 2);
                    vkCmdWriteTimestamp2(frame.cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, pool, q);
                    ok = net.record(frame);
                    vkCmdWriteTimestamp2(frame.cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, pool, q + 1);
                }
            net.setEncoderReuse(fg::EncoderReuse::None);
            std::vector<uint64_t> stamps(qi.queryCount);
            if (submitAndWait(ctx, frame) && ok &&
                vkGetQueryPoolResults(ctx.device(), pool, 0, qi.queryCount, stamps.size() * 8, stamps.data(), 8,
                    VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
                double* best[3] = {&total, &shift, &same};
                for (int r = 0; r < kRounds; ++r)
                    for (int m = 0; m < 3; ++m) {
                        const size_t q = size_t((r * 3 + m) * 2);
                        *best[m] = std::min(*best[m], double(stamps[q + 1] - stamps[q]) * props.limits.timestampPeriod * 1e-6);
                    }
            }
        }
        if (pool) vkDestroyQueryPool(ctx.device(), pool, nullptr);
    }
    std::string detail;
    for (const auto& k : kinds)
        detail += std::format(" {}={:.2f}ms/{}{}", k.kind, k.ms, k.count,
            k.macs ? std::format("({:.0f} GMAC/s)", double(k.macs) / (k.ms * 1e6)) : std::string());
    log::info(kComponent, std::format("fg bench {} {}x{}: {:.2f} ms per frame (plan {:.0f} ms){}; encoder reuse: {:.2f} ms "
        "consecutive pair, {:.2f} ms same pair", net.modelName(), w, h, total, planMs, detail, shift, same));
    // VEYRA_FG_STEP_TIMES=1 lists the 25 slowest steps (of the profiled run), =all every step.
    const char* listSteps = std::getenv("VEYRA_FG_STEP_TIMES");
    if (listSteps && !steps.empty()) {
        const size_t shown = std::string(listSteps) == "all" ? steps.size() : std::min<size_t>(steps.size(), 25);
        std::vector<size_t> order(steps.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return steps[a] > steps[b]; });
        for (size_t k = 0; k < shown; ++k) {
            const auto& s = net.plan().steps[order[k]];
            log::info(kComponent, std::format("  {:6.3f} ms #{:3} {} [{},{},{},{}] code={} {}", steps[order[k]], order[k], s.name,
                s.out.dims[0], s.out.dims[1], s.out.dims[2], s.out.dims[3], uint32_t(s.code), s.macs ? std::format("{:.2f} GMAC", double(s.macs) / 1e9) : ""));
        }
    }
}

} // namespace

int runFgSelfTests(gfx::VulkanContext& ctx, const std::string& shaderDir, bool bench)
{
    int failures = 0, found = 0;
    for (const char* file : kModels) {
        const auto path = fg::locateRifeModel(file);
        if (path.empty()) continue;
        ++found;
        for (const float scale : {1.0f, 0.5f}) {
            if (!checkModel(ctx, shaderDir, path, scale)) ++failures;
            else if (bench && !ctx.adapter().isSoftware()) benchModel(ctx, shaderDir, path, scale);
        }
    }
    if (!found) log::info(kComponent, "SKIP fg: no RIFE model installed (rife_v4.26.onnx / rife_v4.22_lite.onnx, see docs/LINUX.md)");
    return failures;
}

} // namespace veyra::lnx::app
