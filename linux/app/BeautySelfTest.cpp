// GPU self-test of the beauty networks (part of --selftest when the models are
// present; skipped otherwise).
//
// The Windows build checks its kernels against OpenCV reference files. Here the
// reference is an independent, straightforward CPU evaluation of the same model
// file (ONNX graph for YuNet, TFLite graph for the face mesh) on exactly the
// input tensor the GPU used, so packing, plan, bindings and the kernels are all
// covered. It does not prove detection quality on real faces (no face pictures
// are available on this machine), only that the port computes the network.

#include "app/BeautySelfTest.h"

#include "beauty/FaceMeshVk.h"
#include "beauty/ModelPaths.h"
#include "beauty/YuNetVk.h"
#include "common/Log.h"
#include "veyra/beauty/OnnxLite.h"
#include "veyra/beauty/TfliteLite.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <format>
#include <functional>
#include <map>
#include <random>
#include <unordered_map>

namespace veyra::lnx::app {
namespace {

constexpr const char* kComponent = "selftest";

// ---------------------------------------------------------------- CPU tensors
struct Nchw {
    int c = 0, h = 0, w = 0;
    std::vector<float> v;
    Nchw() = default;
    Nchw(int c_, int h_, int w_) : c(c_), h(h_), w(w_), v(size_t(c_) * h_ * w_, 0.0f) {}
    float& at(int k, int y, int x) { return v[(size_t(k) * h + y) * w + x]; }
    float at(int k, int y, int x) const { return v[(size_t(k) * h + y) * w + x]; }
};

Nchw conv(const Nchw& in, const veyra::beauty::OnnxTensor& wt, const veyra::beauty::OnnxTensor* bias, int group, int stride,
    const std::vector<int64_t>& pads)
{
    const int o = int(wt.dims[0]), ig = int(wt.dims[1]), kh = int(wt.dims[2]), kw = int(wt.dims[3]);
    const int pt = pads.size() == 4 ? int(pads[0]) : 0, pl = pads.size() == 4 ? int(pads[1]) : 0;
    const int pb = pads.size() == 4 ? int(pads[2]) : 0, pr = pads.size() == 4 ? int(pads[3]) : 0;
    const int oh = (in.h + pt + pb - kh) / stride + 1, ow = (in.w + pl + pr - kw) / stride + 1;
    Nchw out(o, oh, ow);
    const int og = o / group;
    for (int oc = 0; oc < o; ++oc) {
        const int g = oc / og;
        const float b = bias ? bias->floats[size_t(oc)] : 0.0f;
        for (int y = 0; y < oh; ++y)
            for (int x = 0; x < ow; ++x) {
                double sum = b;
                for (int ic = 0; ic < ig; ++ic)
                    for (int ky = 0; ky < kh; ++ky) {
                        const int sy = y * stride + ky - pt;
                        if (sy < 0 || sy >= in.h) continue;
                        for (int kx = 0; kx < kw; ++kx) {
                            const int sx = x * stride + kx - pl;
                            if (sx < 0 || sx >= in.w) continue;
                            sum += double(wt.floats[((size_t(oc) * ig + ic) * kh + ky) * kw + kx]) * in.at(g * ig + ic, sy, sx);
                        }
                    }
                out.at(oc, y, x) = float(sum);
            }
    }
    return out;
}

// The ONNX graph up to the head convolutions (Transpose / Reshape / Sigmoid skipped).
bool runOnnx(const veyra::beauty::OnnxModel& m, const Nchw& input, std::unordered_map<std::string, Nchw>& values, std::string& error)
{
    values[m.inputs[0].name] = input;
    auto init = [&](const std::string& n) -> const veyra::beauty::OnnxTensor* {
        const auto it = m.initializers.find(n);
        return it == m.initializers.end() ? nullptr : &it->second;
    };
    for (const auto& n : m.nodes) {
        if (n.op == "Transpose" || n.op == "Reshape" || n.op == "Sigmoid") continue;
        const auto in = values.find(n.inputs[0]);
        if (in == values.end()) { error = "reference: missing input " + n.inputs[0]; return false; }
        if (n.op == "Conv") {
            const auto* w = init(n.inputs[1]);
            const auto* b = n.inputs.size() > 2 ? init(n.inputs[2]) : nullptr;
            const auto pads = n.ints.count("pads") ? n.ints.at("pads") : std::vector<int64_t>{};
            values[n.outputs[0]] = conv(in->second, *w, b, int(n.intOr("group", 1)), int(n.intOr("strides", 1)), pads);
        } else if (n.op == "Relu") {
            Nchw t = in->second;
            for (float& v : t.v) v = std::max(v, 0.0f);
            values[n.outputs[0]] = std::move(t);
        } else if (n.op == "MaxPool") {
            const Nchw& s = in->second;
            Nchw t(s.c, s.h / 2, s.w / 2);
            for (int k = 0; k < t.c; ++k)
                for (int y = 0; y < t.h; ++y)
                    for (int x = 0; x < t.w; ++x)
                        t.at(k, y, x) = std::max({s.at(k, 2 * y, 2 * x), s.at(k, 2 * y, 2 * x + 1), s.at(k, 2 * y + 1, 2 * x), s.at(k, 2 * y + 1, 2 * x + 1)});
            values[n.outputs[0]] = std::move(t);
        } else if (n.op == "Resize") {
            const Nchw& s = in->second;
            Nchw t(s.c, s.h * 2, s.w * 2);
            for (int k = 0; k < t.c; ++k)
                for (int y = 0; y < t.h; ++y)
                    for (int x = 0; x < t.w; ++x) t.at(k, y, x) = s.at(k, y / 2, x / 2);
            values[n.outputs[0]] = std::move(t);
        } else if (n.op == "Add") {
            const auto other = values.find(n.inputs[1]);
            if (other == values.end()) { error = "reference: missing add input"; return false; }
            Nchw t = in->second;
            for (size_t i = 0; i < t.v.size(); ++i) t.v[i] += other->second.v[i];
            values[n.outputs[0]] = std::move(t);
        } else {
            error = "reference: unexpected op " + n.op;
            return false;
        }
    }
    return true;
}

// The TFLite graph (NHWC, batch 1): the operators the face mesh uses.
struct Nhwc {
    int h = 0, w = 0, c = 0;
    std::vector<float> v;
    Nhwc() = default;
    Nhwc(int h_, int w_, int c_) : h(h_), w(w_), c(c_), v(size_t(h_) * w_ * c_, 0.0f) {}
    float& at(int y, int x, int k) { return v[(size_t(y) * w + x) * c + k]; }
    float at(int y, int x, int k) const { return v[(size_t(y) * w + x) * c + k]; }
};

bool runTflite(const veyra::beauty::TfliteModel& m, const Nhwc& input, std::vector<Nhwc>& t, std::string& error)
{
    using veyra::beauty::TfliteOp;
    t.assign(m.tensors.size(), Nhwc{});
    t[size_t(m.inputs[0])] = input;
    for (const auto& op : m.operators) {
        const Nhwc& a = t[size_t(op.inputs[0])];
        const auto& shape = m.tensors[size_t(op.outputs[0])].shape;
        if (shape.size() != 4) { error = "reference: output rank"; return false; }
        Nhwc out(shape[1], shape[2], shape[3]);
        const auto samePad = [](int in, int outSize, int stride, int k) { return std::max((outSize - 1) * stride + k - in, 0) / 2; };
        switch (op.op) {
        case TfliteOp::Conv2D: case TfliteOp::DepthwiseConv2D: {
            const auto& w = m.tensors[size_t(op.inputs[1])];
            const auto& b = m.tensors[size_t(op.inputs[2])];
            const bool depthwise = op.op == TfliteOp::DepthwiseConv2D;
            const int k = w.shape[1], stride = op.strideW;
            const int pt = op.samePadding ? samePad(a.h, out.h, stride, k) : 0, pl = op.samePadding ? samePad(a.w, out.w, stride, k) : 0;
            for (int y = 0; y < out.h; ++y)
                for (int x = 0; x < out.w; ++x)
                    for (int o = 0; o < out.c; ++o) {
                        double sum = b.floats[size_t(o)];
                        for (int ky = 0; ky < k; ++ky) {
                            const int sy = y * stride + ky - pt;
                            if (sy < 0 || sy >= a.h) continue;
                            for (int kx = 0; kx < k; ++kx) {
                                const int sx = x * stride + kx - pl;
                                if (sx < 0 || sx >= a.w) continue;
                                if (depthwise) sum += double(w.floats[(size_t(ky) * k + kx) * out.c + o]) * a.at(sy, sx, o);
                                else
                                    for (int i = 0; i < a.c; ++i)
                                        sum += double(w.floats[((size_t(o) * k + ky) * k + kx) * a.c + i]) * a.at(sy, sx, i);
                            }
                        }
                        out.at(y, x, o) = float(sum);
                    }
            break;
        }
        case TfliteOp::MaxPool2D:
            for (int y = 0; y < out.h; ++y)
                for (int x = 0; x < out.w; ++x)
                    for (int o = 0; o < out.c; ++o)
                        out.at(y, x, o) = std::max({a.at(2 * y, 2 * x, o), a.at(2 * y, 2 * x + 1, o), a.at(2 * y + 1, 2 * x, o), a.at(2 * y + 1, 2 * x + 1, o)});
            break;
        case TfliteOp::Pad: // channel padding only (checked by the GPU plan)
            for (int y = 0; y < out.h; ++y)
                for (int x = 0; x < out.w; ++x)
                    for (int o = 0; o < a.c; ++o) out.at(y, x, o) = a.at(y, x, o);
            break;
        case TfliteOp::Add: {
            const Nhwc& b = t[size_t(op.inputs[1])];
            for (size_t i = 0; i < out.v.size(); ++i) out.v[i] = a.v[i] + b.v[i];
            break;
        }
        case TfliteOp::Prelu: {
            const auto& slope = m.tensors[size_t(op.inputs[1])].floats;
            for (size_t i = 0; i < out.v.size(); ++i) {
                const float v = a.v[i];
                out.v[i] = v >= 0 ? v : v * slope[i % size_t(out.c)];
            }
            break;
        }
        default: error = "reference: unexpected TFLite operator"; return false;
        }
        t[size_t(op.outputs[0])] = std::move(out);
    }
    return true;
}

// ---------------------------------------------------------------- GPU helpers
struct Upload {
    gfx::Image image;
    gfx::Buffer staging;
};

bool makeSource(gfx::VulkanContext& ctx, uint32_t w, uint32_t h, const std::function<void(uint32_t, uint32_t, float*)>& fill,
    Upload& out)
{
    if (!ctx.createImage2D(w, h, VK_FORMAT_R32G32B32A32_SFLOAT, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                VK_IMAGE_USAGE_STORAGE_BIT, out.image, "beauty-test-source") ||
        !ctx.createBuffer(VkDeviceSize(w) * h * 16, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true, out.staging, "beauty-test-upload"))
        return false;
    auto* p = static_cast<float*>(out.staging.mapped);
    for (uint32_t y = 0; y < h; ++y)
        for (uint32_t x = 0; x < w; ++x) {
            float* px = p + (size_t(y) * w + x) * 4;
            fill(x, y, px);
            px[3] = 1.0f;
        }
    return true;
}

void recordUpload(VkCommandBuffer cmd, Upload& u)
{
    gfx::VulkanContext::transition(cmd, u.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_COPY_BIT,
        VK_ACCESS_2_TRANSFER_WRITE_BIT);
    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {u.image.width, u.image.height, 1};
    vkCmdCopyBufferToImage(cmd, u.staging.buffer, u.image.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
    gfx::VulkanContext::transition(cmd, u.image, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
}

void copyOut(VkCommandBuffer cmd, VkBuffer from, VkBuffer to, VkDeviceSize bytes)
{
    VkMemoryBarrier2 b{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    b.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    b.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
    b.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
    b.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
    VkDependencyInfo d{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    d.memoryBarrierCount = 1;
    d.pMemoryBarriers = &b;
    vkCmdPipelineBarrier2(cmd, &d);
    const VkBufferCopy c{0, 0, bytes};
    vkCmdCopyBuffer(cmd, from, to, 1, &c);
}

bool submitAndWait(gfx::VulkanContext& ctx, gfx::CommandFrame& frame)
{
    uint64_t value = 0;
    return ctx.submitFrame(frame, VK_NULL_HANDLE, 0, VK_NULL_HANDLE, value) && ctx.waitValue(value);
}

// A picture with structure at several scales (no faces): gradients, discs, stripes, noise.
void pattern(uint32_t x, uint32_t y, float* p)
{
    const float fx = float(x) / 640.0f, fy = float(y) / 360.0f;
    const float disc = std::hypot(fx - 0.4f, fy - 0.5f) < 0.18f ? 0.6f : 0.0f;
    const float stripes = ((x / 7 + y / 11) & 1) ? 0.15f : 0.0f;
    const uint32_t h = (x * 73856093u) ^ (y * 19349663u);
    const float noise = float(h % 1000) / 1000.0f * 0.08f;
    p[0] = std::clamp(0.1f + 0.7f * fx + disc + noise, 0.0f, 1.0f);
    p[1] = std::clamp(0.2f + 0.5f * fy + stripes + noise, 0.0f, 1.0f);
    p[2] = std::clamp(0.6f - 0.4f * fx + 0.3f * disc + noise, 0.0f, 1.0f);
}

} // namespace

int runBeautySelfTests(gfx::VulkanContext& ctx, const std::string& shaderDir)
{
    int failures = 0, total = 0;
    auto report = [&](const std::string& name, bool pass, const std::string& detail) {
        ++total;
        if (!pass) ++failures;
        log::write(pass ? log::Level::Info : log::Level::Error, kComponent,
            std::format("{} beauty/{} {}", pass ? "PASS" : "FAIL", name, detail));
    };

    // ------------------------------------------------------------ YuNet
    const auto faceModel = beauty::locateFaceModel();
    if (faceModel.empty()) {
        log::warn(kComponent, "SKIP beauty: face model not found (see docs/LINUX.md, Beauty)");
        return 0;
    }
    {
        beauty::YuNetVk detector;
        beauty::YuNetConfig config;
        config.ringSlots = 1;
        std::string error;
        if (!detector.initialize(ctx, shaderDir, faceModel, config, error)) {
            report("yunet-init", false, error);
            return failures;
        }
        const uint32_t srcW = 640, srcH = 360, detW = 512, detH = 288; // 288 is a multiple of 32: no padding
        Upload source;
        gfx::Buffer inputCopy, headCopy[3];
        bool ok = makeSource(ctx, srcW, srcH, pattern, source);
        const VkDeviceSize inputBytes = detector.bufferBytes(detector.inputBuffer());
        ok = ok && ctx.createBuffer(inputBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, inputCopy, "yunet-test-input");
        for (uint32_t s = 0; s < 3 && ok; ++s)
            ok = ctx.createBuffer(detector.bufferBytes(detector.headBuffer(s)), VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, headCopy[s],
                "yunet-test-head");
        gfx::CommandFrame frame;
        ok = ok && ctx.beginFrame(frame);
        if (ok) {
            recordUpload(frame.cmd, source);
            ok = detector.record(frame, 0, {source.image.view, srcW, srcH, false}, detW, detH);
            if (ok) {
                copyOut(frame.cmd, detector.inputBuffer(), inputCopy.buffer, inputBytes);
                for (uint32_t s = 0; s < 3; ++s) copyOut(frame.cmd, detector.headBuffer(s), headCopy[s].buffer, headCopy[s].size);
            }
            ok = submitAndWait(ctx, frame) && ok;
        }
        std::vector<beauty::FaceBox> faces;
        uint32_t raw = 0;
        if (!ok || !detector.collect(0, faces, &raw)) {
            report("yunet-run", false, "record/submit failed");
        } else {
            report("yunet-run", true, std::format("candidates={} faces={} (synthetic picture without faces)", raw, faces.size()));
            // Prep: area average of the sRGB-encoded source, BGR 0..255 (BeautyYuNetPrep.hlsl).
            {
                const auto* in = static_cast<const float*>(inputCopy.mapped);
                const float sx = float(srcW) / detW, sy = float(srcH) / detH;
                const uint32_t taps = std::clamp(uint32_t(std::ceil(std::max(sx, sy))), 1u, 8u);
                auto encode = [](float v) {
                    v = std::clamp(v, 0.0f, 1.0f);
                    return v <= 0.0031308f ? v * 12.92f : 1.055f * std::pow(v, 1.0f / 2.4f) - 0.055f;
                };
                double maxError = 0;
                for (uint32_t y = 0; y < detH; ++y)
                    for (uint32_t x = 0; x < detW; ++x) {
                        double sum[3] = {};
                        for (uint32_t j = 0; j < taps; ++j)
                            for (uint32_t i = 0; i < taps; ++i) {
                                const uint32_t px = std::min(uint32_t((x + (i + 0.5f) / taps) * sx), srcW - 1);
                                const uint32_t py = std::min(uint32_t((y + (j + 0.5f) / taps) * sy), srcH - 1);
                                float c[4];
                                pattern(px, py, c);
                                for (int k = 0; k < 3; ++k) sum[k] += encode(c[k]);
                            }
                        for (int k = 0; k < 3; ++k) {
                            const double expect = sum[2 - k] / (taps * taps) * 255.0; // B, G, R
                            maxError = std::max(maxError, std::abs(in[(size_t(y) * detW + x) * 4 + k] - expect));
                        }
                    }
                report("yunet-prep", maxError <= 0.05, std::format("max error {:.3f} of 255", maxError));
            }
            // CPU reference from the GPU's own input tensor (BGR, channel-last float4).
            veyra::beauty::OnnxModel model;
            std::vector<uint8_t> bytes;
            std::unordered_map<std::string, Nchw> values;
            const bool parsed = veyra::beauty::readFileBytes(faceModel, bytes, error) && veyra::beauty::parseOnnx(bytes, model, error);
            Nchw input(3, int(detH), int(detW));
            const auto* in = static_cast<const float*>(inputCopy.mapped);
            for (uint32_t y = 0; y < detH; ++y)
                for (uint32_t x = 0; x < detW; ++x)
                    for (int c = 0; c < 3; ++c) input.at(c, int(y), int(x)) = in[(size_t(y) * detW + x) * 4 + c];
            if (!parsed || !runOnnx(model, input, values, error)) {
                report("yunet-reference", false, error);
            } else {
                std::unordered_map<std::string, int> producer;
                for (size_t i = 0; i < model.nodes.size(); ++i)
                    for (const auto& o : model.nodes[i].outputs) producer[o] = int(i);
                const char* kType[4] = {"cls", "obj", "bbox", "kps"};
                const int kOffset[4] = {0, 1, 2, 6};
                for (uint32_t s = 0; s < 3; ++s) {
                    double maxError = 0, maxValue = 0;
                    bool found = true;
                    const uint32_t hw = detW >> (3 + s), hh = detH >> (3 + s);
                    const auto* head = static_cast<const float*>(headCopy[s].mapped);
                    for (int t = 0; t < 4; ++t) {
                        // Walk back from the model output to the head convolution.
                        auto it = producer.find(std::format("{}_{}", kType[t], 8u << s));
                        while (it != producer.end() && model.nodes[size_t(it->second)].op != "Conv")
                            it = producer.find(model.nodes[size_t(it->second)].inputs[0]);
                        const auto value = it == producer.end() ? values.end() : values.find(model.nodes[size_t(it->second)].outputs[0]);
                        if (value == values.end()) { found = false; break; }
                        const Nchw& ref = value->second;
                        for (int k = 0; k < ref.c; ++k)
                            for (uint32_t y = 0; y < hh; ++y)
                                for (uint32_t x = 0; x < hw; ++x) {
                                    const double r = ref.at(k, int(y), int(x));
                                    const double g = head[(size_t(y) * hw + x) * 16 + size_t(kOffset[t] + k)];
                                    maxError = std::max(maxError, std::isfinite(g) ? std::abs(g - r) / (1.0 + std::abs(r)) : 1e9);
                                    maxValue = std::max(maxValue, std::abs(r));
                                }
                    }
                    report(std::format("yunet-head-stride{}", 8u << s), found && maxError <= 1e-3,
                        std::format("max relative error {:.2e} (|values| up to {:.1f})", maxError, maxValue));
                }
            }
        }
        ctx.waitIdle();
        ctx.destroyImage(source.image);
        ctx.destroyBuffer(source.staging);
        ctx.destroyBuffer(inputCopy);
        for (auto& b : headCopy) ctx.destroyBuffer(b);
    }

    // ------------------------------------------------------------ face mesh
    const auto meshModel = beauty::locateFaceMeshModel();
    if (meshModel.empty()) {
        log::warn(kComponent, "SKIP beauty mesh: face_landmark.tflite not found");
    } else {
        gfx::Buffer faces, shapes;
        beauty::FaceMeshVk mesh;
        std::string error;
        const VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bool ok = ctx.createBuffer(9 * 64, usage, true, faces, "mesh-test-faces") &&
                  ctx.createBuffer(beauty::FaceMeshVk::kShapeBytes, usage, false, shapes, "mesh-test-shapes");
        if (ok) std::memset(faces.mapped, 0, 9 * 64);
        ok = ok && mesh.initialize(ctx, shaderDir, meshModel, faces.buffer, shapes.buffer, error);
        if (!ok) {
            report("mesh-init", false, error);
        } else {
            constexpr uint32_t kCount = 2, kSide = beauty::FaceMeshVk::kInputSize;
            std::mt19937 rng(11);
            std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
            std::vector<float> input(size_t(kCount) * kSide * kSide * 3);
            for (uint32_t f = 0; f < kCount; ++f)
                for (uint32_t y = 0; y < kSide; ++y)
                    for (uint32_t x = 0; x < kSide; ++x)
                        for (int c = 0; c < 3; ++c) {
                            // A smooth blob plus noise: activations of a realistic range.
                            const float r = std::hypot(float(x) - 96.0f - 10.0f * f, float(y) - 100.0f) / 96.0f;
                            input[((size_t(f) * kSide + y) * kSide + x) * 3 + c] =
                                std::clamp(0.75f - 0.5f * r + 0.15f * c + 0.1f * uniform(rng), 0.0f, 1.0f);
                        }
            std::vector<float> gpu;
            if (!mesh.runNetwork(input, kCount, gpu, error)) {
                report("mesh-network", false, error);
            } else {
                veyra::beauty::TfliteModel model;
                double maxError = 0, maxValue = 0;
                bool refOk = veyra::beauty::loadTflite(meshModel, model, error);
                for (uint32_t f = 0; refOk && f < kCount; ++f) {
                    Nhwc in(int(kSide), int(kSide), 3);
                    std::copy_n(input.begin() + std::ptrdiff_t(size_t(f) * kSide * kSide * 3), in.v.size(), in.v.begin());
                    std::vector<Nhwc> tensors;
                    refOk = runTflite(model, in, tensors, error);
                    if (!refOk) break;
                    for (const auto o : model.outputs) {
                        const Nhwc& ref = tensors[size_t(o)];
                        const size_t base = size_t(f) * (beauty::FaceMeshVk::kLandmarks * 3 + 1);
                        const size_t at = ref.c == 1 ? beauty::FaceMeshVk::kLandmarks * 3 : 0;
                        for (int k = 0; k < ref.c; ++k) {
                            const double r = ref.v[size_t(k)], g = gpu[base + at + size_t(k)];
                            maxError = std::max(maxError, std::isfinite(g) ? std::abs(g - r) / (1.0 + std::abs(r)) : 1e9);
                            maxValue = std::max(maxValue, std::abs(r));
                        }
                    }
                }
                if (!refOk) report("mesh-network", false, error);
                else
                    report("mesh-network", maxError <= 1e-3, std::format("{} crops, 1404 landmarks + flag: max relative error {:.2e} "
                        "(|values| up to {:.1f})", kCount, maxError, maxValue));
            }
        }
        mesh.shutdown();
        ctx.waitIdle();
        ctx.destroyBuffer(faces);
        ctx.destroyBuffer(shapes);
    }

    log::write(failures ? log::Level::Error : log::Level::Info, kComponent,
        std::format("beauty: {} of {} checks passed", total - failures, total));
    return failures;
}

} // namespace veyra::lnx::app
