// SPDX-License-Identifier: GPL-3.0-or-later
// Vulkan recording of the face mesh. The plan section (layer fusion, weight
// packing, tensor placement) is copied verbatim from src/beauty/FaceMeshGpu.cpp
// so both platforms run the same network; keep them in sync.
#include "beauty/FaceMeshVk.h"

#include "common/Log.h"
#include "veyra/beauty/TfliteLite.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <format>

namespace veyra::lnx::beauty {
namespace {

using veyra::beauty::TfliteModel;
using veyra::beauty::TfliteOp;
using veyra::beauty::TfliteOperator;
using veyra::beauty::TfliteTensor;
using FaceMeshGpu = FaceMeshVk; // the copied plan refers to its constants by this name

constexpr uint32_t kConstantDwords = 16;
constexpr uint32_t kNone = 0xffffffffu;
constexpr uint32_t kSide = FaceMeshVk::kInputSize;
constexpr uint32_t kLandmarkValues = FaceMeshVk::kLandmarks * 3;
constexpr uint64_t kStateFloat4s = 2ull * FaceMeshVk::kMaxFaces * (1 + FaceMeshVk::kLandmarks);
constexpr uint64_t kCropFloat4s = 2ull * FaceMeshVk::kMaxFaces;
constexpr uint32_t kMaxFaces = FaceMeshVk::kMaxFaces;

enum class Kind : uint32_t { Crop, Conv, Depthwise, Pointwise, Decode, Count };
constexpr const char* kShaderFile[] = {"BeautyMeshCrop", "BeautyMeshConv", "BeautyMeshDepthwise", "BeautyMeshPointwise",
    "BeautyMeshDecode"};

uint32_t bitsOf(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

struct Tensor {
    uint32_t w = 0, h = 0, q = 0;
    uint64_t offset = 0;
    int lastRead = -1;
    bool pinned = false;
    uint64_t float4s() const { return uint64_t(w) * h * q * FaceMeshVk::kMaxFaces; }
};
struct Layer {
    Kind kind = Kind::Conv;
    int in = -1, res = -1, out = -1;
    uint32_t wOff = 0, bOff = 0, aOff = kNone;
    uint32_t kernel = 1, stride = 1, padTop = 0, padLeft = 0;
    uint32_t residual = 0;
};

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

} // namespace

struct FaceMeshVk::Impl {
    gfx::VulkanContext* context = nullptr;
    std::string description;
    std::vector<Tensor> tensors;
    std::vector<Layer> layers;
    std::vector<float> weights;
    int inputTensor = -1, landmarkTensor = -1, flagTensor = -1;
    uint64_t scratchFloat4s = 0;
    gfx::Buffer weightBuffer, scratch, state;
    bool weightsUploaded = false;
    VkBuffer faces = VK_NULL_HANDLE, shapes = VK_NULL_HANDLE;
    gfx::ComputePass passes[size_t(Kind::Count)];
    uint32_t parity = 0;
    bool ready = false;

    // ------------------------------------------------------------------ plan
    uint32_t allocate(size_t float4s)
    {
        const size_t at = weights.size() / 4;
        weights.resize(weights.size() + float4s * 4, 0.0f);
        return uint32_t(at);
    }
    float& weight(uint32_t float4Index, uint32_t component) { return weights[size_t(float4Index) * 4 + component]; }

    // Convolution [O, k, k, I] (TFLite OHWI) and its bias.
    void packConv(const TfliteTensor& w, const TfliteTensor& b, Layer& l)
    {
        const uint32_t o = uint32_t(w.shape[0]), k = uint32_t(w.shape[1]), in = uint32_t(w.shape[3]);
        const uint32_t oq = (o + 3) / 4, iq = (in + 3) / 4;
        l.wOff = allocate(size_t(oq) * k * k * iq * 4);
        for (uint32_t q = 0; q < oq; ++q)
            for (uint32_t ky = 0; ky < k; ++ky)
                for (uint32_t kx = 0; kx < k; ++kx)
                    for (uint32_t c = 0; c < in; ++c)
                        for (uint32_t j = 0; j < 4 && 4 * q + j < o; ++j)
                            weight(l.wOff + ((q * k + ky) * k + kx) * iq * 4 + c, j) = w.floats[((size_t(4 * q + j) * k + ky) * k + kx) * in + c];
        l.bOff = allocate(oq);
        for (uint32_t c = 0; c < o; ++c) weight(l.bOff + c / 4, c % 4) = b.floats[c];
    }
    // Depthwise [1, 3, 3, C] and its bias.
    void packDepthwise(const TfliteTensor& w, const TfliteTensor& b, Layer& l)
    {
        const uint32_t channels = uint32_t(w.shape[3]), cq = (channels + 3) / 4;
        l.wOff = allocate(size_t(cq) * 9);
        for (uint32_t tap = 0; tap < 9; ++tap)
            for (uint32_t c = 0; c < channels; ++c) weight(l.wOff + (c / 4) * 9 + tap, c % 4) = w.floats[size_t(tap) * channels + c];
        l.bOff = allocate(cq);
        for (uint32_t c = 0; c < channels; ++c) weight(l.bOff + c / 4, c % 4) = b.floats[c];
    }

    int newTensor(uint32_t w, uint32_t h, uint32_t channels)
    {
        Tensor t;
        t.w = w; t.h = h; t.q = (channels + 3) / 4;
        tensors.push_back(t);
        return int(tensors.size()) - 1;
    }

    // The network as fused layers: every convolution, with the residual add (of the
    // block input itself, or of its 2x2 max-pool, channel padded) and the PReLU that
    // follow it folded into the 1x1 convolution. MAX_POOL / PAD / ADD / PRELU appear
    // only inside those patterns; anything else is refused.
    bool buildPlan(const TfliteModel& m, std::string& error)
    {
        const size_t tensorCount = m.tensors.size();
        std::vector<std::vector<int>> consumers(tensorCount);
        std::vector<int> producer(tensorCount, -1);
        for (size_t i = 0; i < m.operators.size(); ++i) {
            for (const auto t : m.operators[i].inputs) if (t >= 0) consumers[size_t(t)].push_back(int(i));
            for (const auto t : m.operators[i].outputs) producer[size_t(t)] = int(i);
        }
        const auto single = [&](int t) { return consumers[size_t(t)].size() == 1 ? consumers[size_t(t)][0] : -1; };
        const auto shapeOf = [&](int t, uint32_t& w, uint32_t& h, uint32_t& c) {
            const auto& s = m.tensors[size_t(t)].shape;
            if (s.size() != 4 || s[0] != 1 || s[1] <= 0 || s[2] <= 0 || s[3] <= 0) return false;
            h = uint32_t(s[1]); w = uint32_t(s[2]); c = uint32_t(s[3]);
            return true;
        };
        if (m.tensors[size_t(m.inputs[0])].shape != std::vector<int32_t>{1, int32_t(kSide), int32_t(kSide), 3}) {
            error = "model input is not 1 x 192 x 192 x 3"; return false;
        }
        std::vector<int> gpu(tensorCount, -1);
        inputTensor = newTensor(kSide, kSide, 3);
        gpu[size_t(m.inputs[0])] = inputTensor;
        std::vector<bool> done(m.operators.size(), false);
        for (size_t i = 0; i < m.operators.size(); ++i) {
            if (done[i]) continue;
            const TfliteOperator& op = m.operators[i];
            // A shortcut's max-pool / padding may come before the 1x1 convolution that
            // takes them in; every operator must have been taken in by the end.
            if (op.op == TfliteOp::MaxPool2D || op.op == TfliteOp::Pad) continue;
            if (op.op != TfliteOp::Conv2D && op.op != TfliteOp::DepthwiseConv2D) {
                error = std::format("operator {} is outside a supported block", i); return false;
            }
            if (op.inputs.size() < 3 || op.inputs[0] < 0 || gpu[size_t(op.inputs[0])] < 0 || op.inputs[1] < 0 || op.inputs[2] < 0 ||
                op.outputs.size() != 1) {
                error = std::format("convolution {} input is not available", i); return false;
            }
            const TfliteTensor& w = m.tensors[size_t(op.inputs[1])];
            const TfliteTensor& b = m.tensors[size_t(op.inputs[2])];
            uint32_t inW, inH, inC, outW, outH, outC;
            if (w.floats.empty() || b.floats.empty() || op.activation != 0 || op.dilationW != 1 || op.dilationH != 1 ||
                op.strideW != op.strideH || op.strideW < 1 || op.strideW > 3 ||
                !shapeOf(op.inputs[0], inW, inH, inC) || !shapeOf(op.outputs[0], outW, outH, outC) || b.floats.size() != outC) {
                error = std::format("convolution {} has an unsupported configuration", i); return false;
            }
            Layer layer;
            layer.in = gpu[size_t(op.inputs[0])];
            layer.stride = uint32_t(op.strideW);
            if (op.op == TfliteOp::Conv2D) {
                if (w.shape.size() != 4 || uint32_t(w.shape[0]) != outC || uint32_t(w.shape[3]) != inC || w.shape[1] != w.shape[2] ||
                    w.shape[1] < 1 || w.shape[1] > 3) {
                    error = std::format("convolution {} weights", i); return false;
                }
                layer.kernel = uint32_t(w.shape[1]);
                layer.kind = layer.kernel == 1 && layer.stride == 1 ? Kind::Pointwise : Kind::Conv;
                packConv(w, b, layer);
            } else {
                if (w.shape != std::vector<int32_t>{1, 3, 3, int32_t(inC)} || op.depthMultiplier != 1 || inC != outC) {
                    error = std::format("depthwise convolution {} weights", i); return false;
                }
                layer.kernel = 3;
                layer.kind = Kind::Depthwise;
                packDepthwise(w, b, layer);
            }
            // TensorFlow SAME: the odd pixel of the padding goes to the bottom / right.
            const auto expected = [&](uint32_t size) {
                return op.samePadding ? (size + layer.stride - 1) / layer.stride : (size - layer.kernel) / layer.stride + 1;
            };
            if (outW != expected(inW) || outH != expected(inH)) { error = std::format("convolution {} output size", i); return false; }
            if (op.samePadding) {
                const auto pad = [&](uint32_t size, uint32_t out) {
                    const int64_t total = std::max<int64_t>(int64_t(out - 1) * layer.stride + layer.kernel - size, 0);
                    return uint32_t(total / 2);
                };
                layer.padTop = pad(inH, outH);
                layer.padLeft = pad(inW, outW);
            }
            int finalOut = op.outputs[0];
            int next = single(finalOut);
            if (layer.kind == Kind::Pointwise && next >= 0 && m.operators[size_t(next)].op == TfliteOp::Add) {
                const TfliteOperator& add = m.operators[size_t(next)];
                if (add.inputs.size() != 2 || add.activation != 0) { error = std::format("residual add {}", next); return false; }
                const int other = add.inputs[0] == finalOut ? add.inputs[1] : add.inputs[0];
                if (other >= 0 && gpu[size_t(other)] >= 0) {
                    const Tensor& r = tensors[size_t(gpu[size_t(other)])];
                    if (r.w != outW || r.h != outH || r.q != (outC + 3) / 4) { error = std::format("residual add {} shapes", next); return false; }
                    layer.res = gpu[size_t(other)];
                    layer.residual = 1;
                } else {
                    int pool = other >= 0 ? producer[size_t(other)] : -1, padOp = -1;
                    if (pool >= 0 && m.operators[size_t(pool)].op == TfliteOp::Pad) {
                        padOp = pool;
                        const TfliteOperator& pad = m.operators[size_t(padOp)];
                        const auto& pads = pad.inputs.size() == 2 && pad.inputs[1] >= 0 ? m.tensors[size_t(pad.inputs[1])].ints : std::vector<int32_t>{};
                        if (pads.size() != 8 || pads[0] || pads[1] || pads[2] || pads[3] || pads[4] || pads[5] || pads[6] || pads[7] < 0 ||
                            single(pad.inputs[0]) != padOp) {
                            error = std::format("shortcut padding {}", padOp); return false;
                        }
                        pool = producer[size_t(pad.inputs[0])];
                    }
                    if (pool < 0 || m.operators[size_t(pool)].op != TfliteOp::MaxPool2D) { error = std::format("residual add {} input", next); return false; }
                    const TfliteOperator& mp = m.operators[size_t(pool)];
                    if (mp.filterW != 2 || mp.filterH != 2 || mp.strideW != 2 || mp.strideH != 2 || mp.samePadding || mp.activation ||
                        mp.inputs.empty() || mp.inputs[0] < 0 || gpu[size_t(mp.inputs[0])] < 0 || single(mp.outputs[0]) != (padOp >= 0 ? padOp : next)) {
                        error = std::format("shortcut pooling {}", pool); return false;
                    }
                    const int source = gpu[size_t(mp.inputs[0])];
                    const Tensor& r = tensors[size_t(source)];
                    if (r.w != outW * 2 || r.h != outH * 2 || r.q > (outC + 3) / 4) { error = std::format("shortcut pooling {} shapes", pool); return false; }
                    layer.res = source;
                    layer.residual = 2;
                    done[size_t(pool)] = true;
                    if (padOp >= 0) done[size_t(padOp)] = true;
                }
                done[size_t(next)] = true;
                finalOut = add.outputs[0];
                next = single(finalOut);
            }
            if (next >= 0 && m.operators[size_t(next)].op == TfliteOp::Prelu) {
                const TfliteOperator& prelu = m.operators[size_t(next)];
                if (prelu.inputs.size() != 2 || prelu.inputs[1] < 0 || m.tensors[size_t(prelu.inputs[1])].floats.size() != outC) {
                    error = std::format("PReLU {} slopes", next); return false;
                }
                const auto& slopes = m.tensors[size_t(prelu.inputs[1])].floats;
                layer.aOff = allocate((outC + 3) / 4);
                for (uint32_t c = 0; c < outC; ++c) weight(layer.aOff + c / 4, c % 4) = slopes[c];
                done[size_t(next)] = true;
                finalOut = prelu.outputs[0];
            }
            layer.out = newTensor(outW, outH, outC);
            gpu[size_t(finalOut)] = layer.out;
            layers.push_back(layer);
            done[i] = true;
        }
        for (size_t i = 0; i < m.operators.size(); ++i)
            if (!done[i]) { error = std::format("operator {} is not part of a supported block", i); return false; }
        for (const auto output : m.outputs) {
            uint32_t w, h, c;
            if (output < 0 || gpu[size_t(output)] < 0 || !shapeOf(output, w, h, c) || w != 1 || h != 1) { error = "model outputs"; return false; }
            if (c == kLandmarkValues) landmarkTensor = gpu[size_t(output)];
            else if (c == 1) flagTensor = gpu[size_t(output)];
        }
        if (landmarkTensor < 0 || flagTensor < 0) { error = "expected a 1404-value landmark output and a face flag"; return false; }
        tensors[size_t(landmarkTensor)].pinned = tensors[size_t(flagTensor)].pinned = true;
        for (size_t i = 0; i < layers.size(); ++i) {
            tensors[size_t(layers[i].in)].lastRead = int(i);
            if (layers[i].res >= 0) tensors[size_t(layers[i].res)].lastRead = int(i);
        }
        return true;
    }

    // Tensor placement in the scratch buffer (after the crop parameters): first fit,
    // reusing the space of tensors no later layer reads.
    void placeTensors()
    {
        struct Block { uint64_t offset, size; int tensor; };
        std::vector<Block> live;
        uint64_t end = kCropFloat4s;
        const auto place = [&](int t) {
            const uint64_t size = tensors[size_t(t)].float4s();
            std::sort(live.begin(), live.end(), [](const Block& a, const Block& b) { return a.offset < b.offset; });
            uint64_t at = kCropFloat4s;
            for (const auto& b : live) {
                if (at + size <= b.offset) break;
                at = std::max(at, b.offset + b.size);
            }
            tensors[size_t(t)].offset = at;
            live.push_back({at, size, t});
            end = std::max(end, at + size);
        };
        place(inputTensor);
        for (size_t i = 0; i < layers.size(); ++i) {
            std::erase_if(live, [&](const Block& b) { const Tensor& t = tensors[size_t(b.tensor)]; return !t.pinned && t.lastRead < int(i); });
            place(layers[i].out);
        }
        scratchFloat4s = end;
    }

    void release()
    {
        if (!context) return;
        context->waitIdle();
        for (auto& p : passes) p.destroy();
        context->destroyBuffer(weightBuffer);
        context->destroyBuffer(scratch);
        context->destroyBuffer(state);
    }

    // False while the weights are not on the GPU yet (the frame's upload ring was full): the
    // network must not run on uninitialised weights and state.
    bool upload(const gfx::CommandFrame& frame)
    {
        if (weightsUploaded) return true;
        gfx::UploadAlloc alloc;
        const VkDeviceSize bytes = VkDeviceSize(weights.size()) * 4;
        if (!context->allocUpload(frame, bytes, 16, alloc)) return false;
        std::memcpy(alloc.cpu, weights.data(), bytes);
        const VkBufferCopy copy{alloc.offset, 0, bytes};
        vkCmdCopyBuffer(frame.cmd, alloc.buffer, weightBuffer.buffer, 1, &copy);
        // State starts as "no history" (zeros), like a fresh D3D12 buffer.
        vkCmdFillBuffer(frame.cmd, state.buffer, 0, VK_WHOLE_SIZE, 0);
        memoryBarrier(frame.cmd);
        weightsUploaded = true;
        return true;
    }

    bool dispatch(const gfx::CommandFrame& frame, VkImageView source, Kind kind, const uint32_t* constants, uint32_t groupsX,
        uint32_t groupsZ)
    {
        std::vector<gfx::PassResource> r{gfx::PassResource::srvBuffer(0, weightBuffer.buffer),
            gfx::PassResource::srvBuffer(1, faces), gfx::PassResource::uavBuffer(0, scratch.buffer),
            gfx::PassResource::uavBuffer(1, shapes), gfx::PassResource::uavBuffer(2, state.buffer)};
        if (source) r.push_back(gfx::PassResource::srv(2, source));
        return passes[size_t(kind)].dispatch(frame, r, constants, kConstantDwords * 4, groupsX, 1, groupsZ);
    }

    bool recordLayers(const gfx::CommandFrame& frame, uint32_t capacity, uint32_t forced)
    {
        for (const auto& l : layers) {
            const Tensor& in = tensors[size_t(l.in)];
            const Tensor& out = tensors[size_t(l.out)];
            uint32_t c[kConstantDwords]{};
            c[0] = in.w; c[1] = in.h; c[2] = in.q;
            c[3] = out.w; c[4] = out.h; c[5] = out.q;
            c[6] = l.wOff; c[7] = l.bOff; c[8] = l.aOff;
            c[9] = uint32_t(in.offset); c[10] = uint32_t(out.offset);
            c[11] = l.res >= 0 ? uint32_t(tensors[size_t(l.res)].offset) : 0u;
            c[12] = (l.res >= 0 ? tensors[size_t(l.res)].q : 0u) | (l.residual << 16);
            c[13] = l.kernel | (l.stride << 8) | (l.padTop << 16) | (l.padLeft << 24);
            c[14] = capacity; c[15] = forced;
            if (!dispatch(frame, VK_NULL_HANDLE, l.kind, c, (out.w * out.h * out.q + 63) / 64, capacity)) return false;
            memoryBarrier(frame.cmd);
        }
        return true;
    }
};

FaceMeshVk::FaceMeshVk() : impl_(std::make_unique<Impl>()) {}
FaceMeshVk::~FaceMeshVk() { shutdown(); }
bool FaceMeshVk::ready() const { return impl_->ready; }
const std::string& FaceMeshVk::description() const { return impl_->description; }

bool FaceMeshVk::initialize(gfx::VulkanContext& context, const std::string& shaderDir, const std::filesystem::path& model,
    VkBuffer faces, VkBuffer shapes, std::string& error)
{
    shutdown();
    if (!faces || !shapes) { error = "invalid face mesh configuration"; return false; }
    if (model.empty()) { error = "face mesh model file not found"; return false; }
    TfliteModel m;
    if (!veyra::beauty::loadTflite(model, m, error)) return false;
    Impl& d = *impl_;
    d.context = &context;
    d.faces = faces;
    d.shapes = shapes;
    if (!d.buildPlan(m, error)) { shutdown(); return false; }
    d.placeTensors();
    const VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (!context.createBuffer(d.scratchFloat4s * 16, usage, false, d.scratch, "mesh-scratch") ||
        !context.createBuffer(kStateFloat4s * 16, usage, false, d.state, "mesh-state") ||
        !context.createBuffer(uint64_t(d.weights.size()) * 4, usage, false, d.weightBuffer, "mesh-weights")) {
        error = "face mesh buffer allocation failed";
        shutdown();
        return false;
    }
    for (size_t k = 0; k < size_t(Kind::Count); ++k)
        if (!d.passes[k].create(context, (std::filesystem::path(shaderDir) / (std::string(kShaderFile[k]) + ".spv")).string(), error)) {
            shutdown();
            return false;
        }
    d.description = std::format("MediaPipe face mesh: {} operators, {} GPU layers, {} weights, scratch {:.1f} MiB for {} faces",
        m.operators.size(), d.layers.size(), d.weights.size(), double(d.scratchFloat4s) * 16.0 / 1048576.0, kMaxFaces);
    d.ready = true;
    log::info("beauty-mesh", d.description + "; model " + model.filename().string());
    return true;
}

void FaceMeshVk::shutdown()
{
    impl_->release();
    impl_->~Impl();
    new (impl_.get()) Impl{};
}

bool FaceMeshVk::record(const gfx::CommandFrame& frame, const Frame& f)
{
    Impl& d = *impl_;
    if (!d.ready || !f.source || !f.width || !f.height) return false;
    if (!d.upload(frame)) return false;   // tried again next frame
    const uint32_t capacity = std::clamp(f.maxFaces, 1u, kMaxFaces);
    uint32_t c[kConstantDwords]{};
    c[0] = f.width; c[1] = f.height; c[2] = f.hdr ? 1u : 0u;
    c[3] = kSide; c[4] = kSide; c[5] = 1;
    c[6] = bitsOf(kCropScale);
    c[10] = uint32_t(d.tensors[size_t(d.inputTensor)].offset);
    c[11] = 0;
    c[14] = capacity;
    if (!d.dispatch(frame, f.source, Kind::Crop, c, (kSide * kSide + 63) / 64, capacity)) return false;
    memoryBarrier(frame.cmd);
    if (!d.recordLayers(frame, capacity, 0)) return false;
    uint32_t k[kConstantDwords]{};
    k[0] = f.width; k[1] = f.height;
    k[6] = bitsOf(f.restCutoff); k[7] = bitsOf(f.speedFactor); k[8] = bitsOf(f.speedCutoff);
    k[9] = uint32_t(d.tensors[size_t(d.landmarkTensor)].offset);
    k[10] = uint32_t(d.tensors[size_t(d.flagTensor)].offset);
    k[11] = 0;
    k[12] = bitsOf(f.dtMs);
    k[13] = (f.reset ? 1u : 0u) | (f.still ? 2u : 0u) | (d.parity << 2);
    k[14] = capacity;
    if (!d.dispatch(frame, f.source, Kind::Decode, k, 1, kMaxFaces)) return false;
    memoryBarrier(frame.cmd);
    d.parity ^= 1u;
    return true;
}

bool FaceMeshVk::runNetwork(const std::vector<float>& input, uint32_t count, std::vector<float>& output, std::string& error)
{
    Impl& d = *impl_;
    const size_t perFace = size_t(kSide) * kSide * 3;
    if (!d.ready || !count || count > kMaxFaces || input.size() != perFace * count) { error = "invalid network test input"; return false; }
    gfx::VulkanContext& ctx = *d.context;
    const Tensor& in = d.tensors[size_t(d.inputTensor)];
    const Tensor& landmarks = d.tensors[size_t(d.landmarkTensor)];
    const Tensor& flag = d.tensors[size_t(d.flagTensor)];
    const uint64_t inputBytes = uint64_t(count) * kSide * kSide * 16;
    const uint64_t landmarkBytes = uint64_t(count) * landmarks.q * 16, flagBytes = uint64_t(count) * flag.q * 16;
    gfx::Buffer upload, readback;
    if (!ctx.createBuffer(inputBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true, upload, "mesh-test-input") ||
        !ctx.createBuffer(landmarkBytes + flagBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, readback, "mesh-test-output")) {
        error = "network test buffers";
        return false;
    }
    auto* mapped = static_cast<float*>(upload.mapped);
    for (size_t p = 0; p < size_t(count) * kSide * kSide; ++p) {
        mapped[p * 4] = input[p * 3]; mapped[p * 4 + 1] = input[p * 3 + 1]; mapped[p * 4 + 2] = input[p * 3 + 2]; mapped[p * 4 + 3] = 0.0f;
    }
    gfx::CommandFrame frame;
    bool ok = ctx.beginFrame(frame);
    if (ok) {
        ok = d.upload(frame);
        const VkBufferCopy toScratch{0, in.offset * 16, inputBytes};
        vkCmdCopyBuffer(frame.cmd, upload.buffer, d.scratch.buffer, 1, &toScratch);
        memoryBarrier(frame.cmd);
        ok = d.recordLayers(frame, count, count) && ok;
        const VkBufferCopy outs[] = {{landmarks.offset * 16, 0, landmarkBytes}, {flag.offset * 16, landmarkBytes, flagBytes}};
        vkCmdCopyBuffer(frame.cmd, d.scratch.buffer, readback.buffer, 2, outs);
        uint64_t value = 0;
        ok = ctx.submitFrame(frame, VK_NULL_HANDLE, 0, VK_NULL_HANDLE, value) && ok && ctx.waitValue(value);
    }
    if (ok) {
        const auto* result = static_cast<const float*>(readback.mapped);
        output.assign(size_t(count) * (kLandmarkValues + 1), 0.0f);
        for (uint32_t face = 0; face < count; ++face) {
            std::memcpy(output.data() + size_t(face) * (kLandmarkValues + 1), result + size_t(face) * landmarks.q * 4, kLandmarkValues * 4);
            output[size_t(face) * (kLandmarkValues + 1) + kLandmarkValues] = result[landmarkBytes / 4 + size_t(face) * flag.q * 4];
        }
    } else if (error.empty()) {
        error = "network test submit failed";
    }
    ctx.waitIdle();
    ctx.destroyBuffer(upload);
    ctx.destroyBuffer(readback);
    return ok;
}

} // namespace veyra::lnx::beauty
