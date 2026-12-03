// SPDX-License-Identifier: GPL-3.0-or-later
// Vulkan recording of the YuNet face detector. The plan section (layer list,
// weight packing, liveness) is copied verbatim from src/beauty/YuNetGpu.cpp so
// both platforms run the same network; keep them in sync.
#include "beauty/YuNetVk.h"

#include "common/Log.h"
#include "veyra/beauty/OnnxLite.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <format>
#include <map>
#include <set>
#include <unordered_map>

namespace veyra::lnx::beauty {
namespace {

using veyra::beauty::OnnxModel;
using veyra::beauty::OnnxNode;
using veyra::beauty::OnnxTensor;
using veyra::beauty::OnnxValueInfo;

constexpr const char* kComponent = "beauty-detect";
constexpr uint32_t kConstantDwords = 16;
constexpr uint32_t kMaxTaps = 8;

enum class Kind : uint8_t { Prep, Stem, Pointwise, Depthwise, Pool, UpAdd, Decode, Count };
constexpr const char* kShaderFile[] = {"BeautyYuNetPrep", "BeautyYuNetStem", "BeautyYuNetPointwise",
    "BeautyYuNetDepthwise", "BeautyYuNetPool", "BeautyYuNetUpAdd", "BeautyYuNetDecode"};

struct TensorDesc {
    std::string name;
    uint32_t quads = 0;
    uint32_t shift = 0;
    int firstWrite = -1, lastRead = -1;
    int buffer = -1;
    bool pinned = false;
};

struct LayerDesc {
    Kind kind = Kind::Stem;
    int in0 = -1, in1 = -1, out = -1;
    uint32_t wOff = 0, bOff = 0;
    bool relu = false;
    int scale = -1;
    std::string name;
};

uint32_t bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

// Compute -> compute (and copy) visibility for every buffer: the D3D12 UAV barrier(null).
void memoryBarrier(VkCommandBuffer cmd)
{
    VkMemoryBarrier2 b{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    b.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    b.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
    b.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT |
                     VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
    b.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_READ_BIT |
                      VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT;
    VkDependencyInfo d{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    d.memoryBarrierCount = 1;
    d.pMemoryBarriers = &b;
    vkCmdPipelineBarrier2(cmd, &d);
}

} // namespace

void nonMaxSuppression(std::vector<FaceBox>& boxes, float iouThreshold)
{
    // Same rule as OpenCV's FaceDetectorYN (copied from YuNetGpu::nonMaxSuppression).
    std::sort(boxes.begin(), boxes.end(), [](const FaceBox& a, const FaceBox& b) { return a.score != b.score ? a.score > b.score : a.id < b.id; });
    struct Rect { int x, y, w, h; };
    const auto rect = [](const FaceBox& b) { return Rect{int(b.x), int(b.y), int(b.w), int(b.h)}; };
    std::vector<FaceBox> kept;
    for (const FaceBox& b : boxes) {
        const Rect r = rect(b);
        bool suppressed = false;
        for (const FaceBox& k : kept) {
            const Rect q = rect(k);
            const int x1 = std::max(r.x, q.x), y1 = std::max(r.y, q.y);
            const int x2 = std::min(r.x + r.w, q.x + q.w), y2 = std::min(r.y + r.h, q.y + q.h);
            const int inter = x2 > x1 && y2 > y1 ? (x2 - x1) * (y2 - y1) : 0;
            const int uni = r.w * r.h + q.w * q.h - inter;
            if (uni > 0 && float(inter) / float(uni) > iouThreshold) { suppressed = true; break; }
        }
        if (!suppressed) kept.push_back(b);
    }
    boxes = std::move(kept);
}

struct YuNetVk::Impl {
    gfx::VulkanContext* context = nullptr;
    YuNetConfig cfg;
    std::string description;
    std::vector<TensorDesc> tensors;
    std::vector<LayerDesc> layers;
    std::vector<float> weights;
    std::vector<gfx::Buffer> buffers;
    std::vector<uint64_t> bufferBytes;
    gfx::Buffer weightBuffer;
    bool weightsUploaded = false;
    gfx::ComputePass passes[size_t(Kind::Count)];
    std::vector<gfx::Buffer> candidates, readbacks;
    uint64_t candidateBytes = 0;
    int headTensor[3] = {-1, -1, -1};
    int inputTensor = -1;
    uint64_t workingSet = 0;
    bool ready = false;

    // ------------------------------------------------------------------ plan
    uint32_t allocate(size_t float4Count)
    {
        const size_t offset = weights.size() / 4;
        weights.resize(weights.size() + float4Count * 4, 0.0f);
        return uint32_t(offset);
    }

    int newTensor(const std::string& name, uint32_t quads, uint32_t shift, bool pinned = false)
    {
        TensorDesc t;
        t.name = name; t.quads = quads; t.shift = shift; t.pinned = pinned;
        tensors.push_back(std::move(t));
        return int(tensors.size()) - 1;
    }

    // Packs one convolution into the shared weight array; returns false for a
    // shape the kernels do not implement.
    bool packStem(const OnnxTensor& w, const OnnxTensor& b, LayerDesc& layer, std::string& error)
    {
        if (w.dims.size() != 4 || w.dims[1] != 3 || w.dims[2] != 3 || w.dims[3] != 3 || w.dims[0] % 4 || b.floats.size() != size_t(w.dims[0])) {
            error = "stem convolution shape"; return false;
        }
        const size_t cout = size_t(w.dims[0]), quads = cout / 4;
        layer.wOff = allocate(quads * 9 * 3);
        layer.bOff = allocate(quads);
        for (size_t q = 0; q < quads; ++q) {
            for (size_t t = 0; t < 9; ++t) for (size_t c = 0; c < 3; ++c) for (size_t k = 0; k < 4; ++k)
                weights[(layer.wOff + (q * 9 + t) * 3 + c) * 4 + k] = w.floats[((4 * q + k) * 3 + c) * 9 + t];
            for (size_t k = 0; k < 4; ++k) weights[(layer.bOff + q) * 4 + k] = b.floats[4 * q + k];
        }
        return true;
    }

    bool packPointwise(const std::vector<float>& w, const std::vector<float>& b, size_t cout, size_t cin, LayerDesc& layer, std::string& error)
    {
        if (cout % 4 || cin % 4 || w.size() != cout * cin || b.size() != cout) { error = "pointwise convolution shape"; return false; }
        layer.wOff = allocate(cout / 4 * cin);
        layer.bOff = allocate(cout / 4);
        for (size_t g = 0; g < cout / 4; ++g) {
            for (size_t c = 0; c < cin; ++c) for (size_t k = 0; k < 4; ++k)
                weights[(layer.wOff + g * cin + c) * 4 + k] = w[(4 * g + k) * cin + c];
            for (size_t k = 0; k < 4; ++k) weights[(layer.bOff + g) * 4 + k] = b[4 * g + k];
        }
        return true;
    }

    bool packDepthwise(const std::vector<float>& w, const std::vector<float>& b, size_t channels, LayerDesc& layer, std::string& error)
    {
        if (channels % 4 || w.size() != channels * 9 || b.size() != channels) { error = "depthwise convolution shape"; return false; }
        layer.wOff = allocate(channels / 4 * 9);
        layer.bOff = allocate(channels / 4);
        for (size_t q = 0; q < channels / 4; ++q) {
            for (size_t t = 0; t < 9; ++t) for (size_t k = 0; k < 4; ++k)
                weights[(layer.wOff + q * 9 + t) * 4 + k] = w[(4 * q + k) * 9 + t];
            for (size_t k = 0; k < 4; ++k) weights[(layer.bOff + q) * 4 + k] = b[4 * q + k];
        }
        return true;
    }

    bool buildPlan(const OnnxModel& model, std::string& error)
    {
        static const std::set<std::string> allowed = {"Conv", "Relu", "MaxPool", "Resize", "Add", "Transpose", "Reshape", "Sigmoid"};
        for (const auto& n : model.nodes) if (!allowed.count(n.op)) { error = "unsupported operator " + n.op; return false; }
        if (model.opset < 9 || model.opset > 21) { error = std::format("unexpected opset {}", model.opset); return false; }
        if (model.inputs.size() != 1 || model.inputs[0].dims.size() != 4 || model.inputs[0].dims[1] != 3) {
            error = "model input is not a single NCHW RGB tensor"; return false;
        }
        std::unordered_map<std::string, int> producer, consumers;
        for (size_t i = 0; i < model.nodes.size(); ++i) {
            for (const auto& o : model.nodes[i].outputs) producer[o] = int(i);
            for (const auto& in : model.nodes[i].inputs) ++consumers[in];
        }
        const auto init = [&](const std::string& name) -> const OnnxTensor* {
            const auto it = model.initializers.find(name);
            return it == model.initializers.end() ? nullptr : &it->second;
        };
        const auto convTensors = [&](const OnnxNode& n, const OnnxTensor*& w, const OnnxTensor*& b) {
            w = n.inputs.size() > 1 ? init(n.inputs[1]) : nullptr;
            b = n.inputs.size() > 2 ? init(n.inputs[2]) : nullptr;
            return w && b && w->dataType == 1 && b->dataType == 1 && w->floats.size() == w->elementCount() && b->floats.size() == b->elementCount();
        };

        // 1. The twelve head outputs: trace each back to its (1x1, depthwise 3x3) pair.
        struct HeadChain { int pw = -1, dw = -1; std::string feature; };
        static const char* kTypeName[4] = {"cls", "obj", "bbox", "kps"};
        static const size_t kTypeChannels[4] = {1, 1, 4, 10};
        static const uint32_t kStrides[3] = {8, 16, 32};
        HeadChain heads[4][3];
        std::vector<bool> headNode(model.nodes.size(), false);
        for (int t = 0; t < 4; ++t) for (int s = 0; s < 3; ++s) {
            const std::string output = std::format("{}_{}", kTypeName[t], kStrides[s]);
            if (std::none_of(model.outputs.begin(), model.outputs.end(), [&](const OnnxValueInfo& o) { return o.name == output; })) {
                error = "missing model output " + output; return false;
            }
            const auto at = producer.find(output);
            int n = at == producer.end() ? -1 : at->second;
            const auto step = [&](const char* op) -> bool {
                if (n < 0 || model.nodes[size_t(n)].op != op || model.nodes[size_t(n)].inputs.empty()) { error = std::format("head {} does not match the expected {} chain", output, op); return false; }
                headNode[size_t(n)] = true;
                return true;
            };
            const auto advance = [&]() { const auto it = producer.find(model.nodes[size_t(n)].inputs[0]); n = it == producer.end() ? -1 : it->second; };
            if (t < 2) { if (!step("Sigmoid")) return false; advance(); }
            if (!step("Reshape")) return false;
            advance();
            if (!step("Transpose")) return false;
            advance();
            if (!step("Conv")) return false;
            heads[t][s].dw = n; advance();
            if (!step("Conv")) return false;
            heads[t][s].pw = n;
            heads[t][s].feature = model.nodes[size_t(n)].inputs[0];
            const auto& pw = model.nodes[size_t(heads[t][s].pw)];
            const auto& dw = model.nodes[size_t(heads[t][s].dw)];
            const OnnxTensor *pww, *pwb, *dww, *dwb;
            if (!convTensors(pw, pww, pwb) || !convTensors(dw, dww, dwb)) { error = "head convolution weights"; return false; }
            const size_t c = kTypeChannels[t];
            if (pww->dims.size() != 4 || size_t(pww->dims[0]) != c || pww->dims[1] != 64 || pww->dims[2] != 1 || pww->dims[3] != 1 ||
                dww->dims.size() != 4 || size_t(dww->dims[0]) != c || dww->dims[1] != 1 || dww->dims[2] != 3 || dww->dims[3] != 3 ||
                pw.intOr("group", 1) != 1 || dw.intOr("group", 1) != int64_t(c)) {
                error = "head convolution shapes"; return false;
            }
        }
        for (int s = 0; s < 3; ++s) for (int t = 1; t < 4; ++t)
            if (heads[t][s].feature != heads[0][s].feature) { error = "head branches use different features"; return false; }

        // 2. Backbone and neck: everything that is not part of a head.
        inputTensor = newTensor(model.inputs[0].name, 1, 0, true);
        std::unordered_map<std::string, int> tensorOf;
        tensorOf[model.inputs[0].name] = inputTensor;
        std::unordered_map<std::string, std::string> upsampled;     // Resize output -> its input
        for (size_t i = 0; i < model.nodes.size(); ++i) {
            if (headNode[i]) continue;
            const OnnxNode& node = model.nodes[i];
            LayerDesc layer;
            layer.name = node.name.empty() ? node.outputs[0] : node.name;
            if (node.op == "Conv") {
                const OnnxTensor *w, *b;
                if (!convTensors(node, w, b) || w->dims.size() != 4) { error = "convolution weights in " + layer.name; return false; }
                const auto in = tensorOf.find(node.inputs[0]);
                if (in == tensorOf.end()) { error = "convolution input is not available: " + node.inputs[0]; return false; }
                const TensorDesc inDesc = tensors[size_t(in->second)];
                const int64_t group = node.intOr("group", 1), stride = node.intOr("strides", 1);
                const int64_t cout = w->dims[0], cinPerGroup = w->dims[1], kh = w->dims[2], kw = w->dims[3];
                uint32_t outShift = inDesc.shift;
                if (kh == 3 && kw == 3 && group == 1 && stride == 2 && cinPerGroup == 3 && inDesc.quads == 1) {
                    layer.kind = Kind::Stem; outShift += 1;
                    if (!packStem(*w, *b, layer, error)) return false;
                } else if (kh == 1 && kw == 1 && group == 1 && stride == 1 && size_t(cinPerGroup) == size_t(inDesc.quads) * 4) {
                    layer.kind = Kind::Pointwise;
                    if (!packPointwise(w->floats, b->floats, size_t(cout), size_t(cinPerGroup), layer, error)) return false;
                } else if (kh == 3 && kw == 3 && group == cout && cinPerGroup == 1 && stride == 1 && size_t(cout) == size_t(inDesc.quads) * 4) {
                    layer.kind = Kind::Depthwise;
                    if (!packDepthwise(w->floats, b->floats, size_t(cout), layer, error)) return false;
                } else { error = "unsupported convolution configuration in " + layer.name; return false; }
                std::string outName = node.outputs[0];
                if (i + 1 < model.nodes.size() && !headNode[i + 1] && model.nodes[i + 1].op == "Relu" &&
                    model.nodes[i + 1].inputs[0] == node.outputs[0] && consumers[node.outputs[0]] == 1) {
                    layer.relu = true;
                    outName = model.nodes[i + 1].outputs[0];
                    ++i;
                }
                layer.in0 = in->second;
                layer.out = newTensor(outName, uint32_t(cout / 4), outShift);
                tensorOf[outName] = layer.out;
            } else if (node.op == "MaxPool") {
                const auto in = tensorOf.find(node.inputs[0]);
                const auto& k = node.ints.find("kernel_shape");
                if (in == tensorOf.end() || k == node.ints.end() || k->second != std::vector<int64_t>{2, 2} || node.intOr("strides", 0) != 2) { error = "unsupported pooling in " + layer.name; return false; }
                layer.kind = Kind::Pool;
                layer.in0 = in->second;
                layer.out = newTensor(node.outputs[0], tensors[size_t(in->second)].quads, tensors[size_t(in->second)].shift + 1);
                tensorOf[node.outputs[0]] = layer.out;
            } else if (node.op == "Resize") {
                const OnnxTensor* scales = node.inputs.size() > 2 ? init(node.inputs[2]) : nullptr;
                const auto mode = node.strings.find("mode");
                if (!scales || scales->floats != std::vector<float>{1, 1, 2, 2} || mode == node.strings.end() || mode->second != "nearest") {
                    error = "unsupported resize in " + layer.name; return false;
                }
                upsampled[node.outputs[0]] = node.inputs[0];
                continue;       // fused into the Add that consumes it
            } else if (node.op == "Add") {
                std::string coarseName, skipName;
                if (upsampled.count(node.inputs[1])) { coarseName = upsampled[node.inputs[1]]; skipName = node.inputs[0]; }
                else if (upsampled.count(node.inputs[0])) { coarseName = upsampled[node.inputs[0]]; skipName = node.inputs[1]; }
                else { error = "unsupported add in " + layer.name; return false; }
                const auto coarse = tensorOf.find(coarseName), skip = tensorOf.find(skipName);
                if (coarse == tensorOf.end() || skip == tensorOf.end()) { error = "add inputs are not available in " + layer.name; return false; }
                const TensorDesc& c = tensors[size_t(coarse->second)];
                const TensorDesc& s = tensors[size_t(skip->second)];
                if (c.quads != s.quads || c.shift != s.shift + 1) { error = "add operand shapes differ in " + layer.name; return false; }
                layer.kind = Kind::UpAdd;
                layer.in0 = coarse->second; layer.in1 = skip->second;
                layer.out = newTensor(node.outputs[0], s.quads, s.shift);
                tensorOf[node.outputs[0]] = layer.out;
            } else { error = "unexpected operator " + node.op + " outside the heads"; return false; }
            layers.push_back(std::move(layer));
        }

        // 3. Heads: the four branches of a stride share their input, so their 1x1
        // convolutions and depthwise 3x3 convolutions are concatenated channel-wise
        // (cls, obj, box x4, landmarks x10) into one 16-channel pair per stride.
        for (int s = 0; s < 3; ++s) {
            const auto feature = tensorOf.find(heads[0][s].feature);
            if (feature == tensorOf.end() || tensors[size_t(feature->second)].shift != 3 + uint32_t(s) || tensors[size_t(feature->second)].quads != 16) {
                error = std::format("head feature for stride {} has an unexpected shape", kStrides[s]); return false;
            }
            std::vector<float> pw, pwBias, dw, dwBias;
            for (int t : {0, 1, 2, 3}) {
                const OnnxTensor *w, *b;
                (void)convTensors(model.nodes[size_t(heads[t][s].pw)], w, b);
                pw.insert(pw.end(), w->floats.begin(), w->floats.end());
                pwBias.insert(pwBias.end(), b->floats.begin(), b->floats.end());
                (void)convTensors(model.nodes[size_t(heads[t][s].dw)], w, b);
                dw.insert(dw.end(), w->floats.begin(), w->floats.end());
                dwBias.insert(dwBias.end(), b->floats.begin(), b->floats.end());
            }
            LayerDesc first, second;
            first.kind = Kind::Pointwise; first.name = std::format("head{}-pw", kStrides[s]);
            second.kind = Kind::Depthwise; second.name = std::format("head{}-dw", kStrides[s]);
            if (!packPointwise(pw, pwBias, 16, 64, first, error) || !packDepthwise(dw, dwBias, 16, second, error)) return false;
            first.in0 = feature->second;
            first.out = newTensor(std::format("head{}-pre", kStrides[s]), 4, 3 + uint32_t(s));
            second.in0 = first.out;
            second.out = newTensor(std::format("head{}", kStrides[s]), 4, 3 + uint32_t(s), true);
            headTensor[s] = second.out;
            layers.push_back(std::move(first));
            layers.push_back(std::move(second));
        }
        for (int s = 0; s < 3; ++s) {
            LayerDesc decode;
            decode.kind = Kind::Decode; decode.scale = s; decode.in0 = headTensor[s];
            decode.name = std::format("decode{}", kStrides[s]);
            layers.push_back(std::move(decode));
        }

        // The prep layer is layer 0 conceptually: it writes the input tensor.
        LayerDesc prep;
        prep.kind = Kind::Prep; prep.out = inputTensor; prep.name = "prep";
        layers.insert(layers.begin(), std::move(prep));

        // Liveness (first write / last read) for buffer sharing.
        for (size_t i = 0; i < layers.size(); ++i) {
            const LayerDesc& l = layers[i];
            for (const int t : {l.in0, l.in1}) if (t >= 0) tensors[size_t(t)].lastRead = std::max(tensors[size_t(t)].lastRead, int(i));
            if (l.out >= 0 && tensors[size_t(l.out)].firstWrite < 0) tensors[size_t(l.out)].firstWrite = int(i);
        }
        description = std::format("YuNet-compatible CNN: opset {}, {} nodes, {} GPU layers, {} weights, input {} (producer {})",
            model.opset, model.nodes.size(), layers.size(), weights.size(), model.inputs[0].name, model.producer);
        return true;
    }

    // ------------------------------------------------------------- resources
    uint64_t tensorBytes(const TensorDesc& t) const
    {
        const uint64_t w = std::max<uint64_t>(1, cfg.maxWidth >> t.shift), h = std::max<uint64_t>(1, cfg.maxHeight >> t.shift);
        return w * h * t.quads * 16;
    }

    bool createBuffers(std::string& error)
    {
        const VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                         VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        std::vector<int> owner;
        for (size_t i = 0; i < layers.size(); ++i) {
            for (size_t b = 0; b < owner.size(); ++b)
                if (owner[b] >= 0 && !tensors[size_t(owner[b])].pinned && tensors[size_t(owner[b])].lastRead < int(i)) owner[b] = -1;
            const int out = layers[i].out;
            if (out < 0 || tensors[size_t(out)].buffer >= 0) continue;
            TensorDesc& t = tensors[size_t(out)];
            const uint64_t need = tensorBytes(t);
            int pick = -1;
            if (!t.pinned) for (size_t b = 0; b < owner.size(); ++b)
                if (owner[b] < 0 && bufferBytes[b] >= need && (pick < 0 || bufferBytes[b] < bufferBytes[size_t(pick)])) pick = int(b);
            if (pick < 0) {
                gfx::Buffer buffer;
                if (!context->createBuffer(need, usage, false, buffer, "yunet-tensor")) {
                    error = std::format("tensor buffer allocation failed ({} bytes)", need);
                    return false;
                }
                buffers.push_back(buffer); bufferBytes.push_back(need); owner.push_back(-1);
                workingSet += need;
                pick = int(buffers.size()) - 1;
            }
            t.buffer = pick;
            owner[size_t(pick)] = out;
        }
        // Weights: device-local; uploaded inside the first recorded frame.
        if (!context->createBuffer(uint64_t(weights.size()) * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                false, weightBuffer, "yunet-weights")) {
            error = "weight buffer allocation failed";
            return false;
        }
        candidateBytes = 16 + uint64_t(cfg.candidateCapacity) * 64;
        for (uint32_t s = 0; s < cfg.ringSlots; ++s) {
            gfx::Buffer c, r;
            if (!context->createBuffer(candidateBytes, usage, false, c, "yunet-candidates") ||
                (cfg.readback && !context->createBuffer(candidateBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, r, "yunet-readback"))) {
                error = "candidate buffer allocation failed";
                return false;
            }
            candidates.push_back(c);
            readbacks.push_back(r);
        }
        return true;
    }

    bool createPipelines(const std::string& shaderDir, std::string& error)
    {
        for (size_t k = 0; k < size_t(Kind::Count); ++k)
            if (!passes[k].create(*context, (std::filesystem::path(shaderDir) / (std::string(kShaderFile[k]) + ".spv")).string(), error))
                return false;
        return true;
    }

    void release()
    {
        if (!context) return;
        context->waitIdle();
        for (auto& p : passes) p.destroy();
        for (auto& b : buffers) context->destroyBuffer(b);
        for (auto& b : candidates) context->destroyBuffer(b);
        for (auto& b : readbacks) context->destroyBuffer(b);
        context->destroyBuffer(weightBuffer);
    }

    VkBuffer bufferOf(int t) const { return t < 0 ? VK_NULL_HANDLE : buffers[size_t(tensors[size_t(t)].buffer)].buffer; }

    // ----------------------------------------------------------------- record
    bool recordLayers(const gfx::CommandFrame& frame, uint32_t slot, const Source& source, uint32_t detWidth, uint32_t detHeight)
    {
        const uint32_t padW = (detWidth + 31) / 32 * 32, padH = (detHeight + 31) / 32 * 32;
        if (!ready || slot >= cfg.ringSlots || detWidth < 32 || detHeight < 32 || padW > cfg.maxWidth || padH > cfg.maxHeight) return false;
        if (!source.view || !source.width || !source.height) return false;
        VkCommandBuffer cmd = frame.cmd;
        if (!weightsUploaded) {
            gfx::UploadAlloc alloc;
            const VkDeviceSize bytes = VkDeviceSize(weights.size()) * 4;
            if (!context->allocUpload(frame, bytes, 16, alloc)) return false;
            std::memcpy(alloc.cpu, weights.data(), bytes);
            const VkBufferCopy copy{alloc.offset, 0, bytes};
            vkCmdCopyBuffer(cmd, alloc.buffer, weightBuffer.buffer, 1, &copy);
            weightsUploaded = true;
        }
        // Empty this slot's candidate list.
        vkCmdFillBuffer(cmd, candidates[slot].buffer, 0, 16, 0);
        memoryBarrier(cmd);

        for (size_t i = 0; i < layers.size(); ++i) {
            const LayerDesc& l = layers[i];
            uint32_t c[kConstantDwords] = {};
            const auto dims = [&](int t, uint32_t& w, uint32_t& h, uint32_t& q) {
                const TensorDesc& d = tensors[size_t(t)];
                w = std::max(1u, padW >> d.shift); h = std::max(1u, padH >> d.shift); q = d.quads;
            };
            if (l.in0 >= 0) dims(l.in0, c[0], c[1], c[2]);
            if (l.out >= 0) dims(l.out, c[3], c[4], c[5]);
            c[6] = l.wOff; c[7] = l.bOff; c[8] = l.relu ? 1u : 0u;
            uint32_t groupsOf = 0;
            std::vector<gfx::PassResource> r{gfx::PassResource::srvBuffer(0, weightBuffer.buffer)};
            switch (l.kind) {
            case Kind::Prep: {
                const uint32_t rw = source.width, rh = source.height;
                const float scale = std::max(float(rw) / float(detWidth), float(rh) / float(detHeight));
                const uint32_t taps = std::clamp(uint32_t(std::ceil(scale)), 1u, kMaxTaps);
                c[3] = padW; c[4] = padH;
                c[9] = rw; c[10] = rh; c[11] = detWidth; c[12] = detHeight; c[13] = source.hdr ? 1u : 0u; c[14] = taps;
                c[15] = 0;
                groupsOf = padW * padH;
                r.push_back(gfx::PassResource::srv(1, source.view));
                r.push_back(gfx::PassResource::uavBuffer(2, bufferOf(l.out)));
                break;
            }
            case Kind::Stem: case Kind::Pointwise: case Kind::Depthwise: case Kind::Pool: case Kind::UpAdd:
                groupsOf = c[3] * c[4] * c[5];
                r.push_back(gfx::PassResource::uavBuffer(0, bufferOf(l.in0)));
                r.push_back(gfx::PassResource::uavBuffer(1, bufferOf(l.in1 >= 0 ? l.in1 : l.in0)));
                r.push_back(gfx::PassResource::uavBuffer(2, bufferOf(l.out)));
                break;
            case Kind::Decode:
                c[3] = padW >> (3 + l.scale); c[4] = padH >> (3 + l.scale);
                c[9] = 8u << l.scale; c[10] = cfg.candidateCapacity; c[11] = bits(cfg.scoreThreshold); c[12] = uint32_t(l.scale);
                groupsOf = c[3] * c[4];
                r.push_back(gfx::PassResource::uavBuffer(0, bufferOf(l.in0)));
                r.push_back(gfx::PassResource::uavBuffer(2, candidates[slot].buffer));
                break;
            default: return false;
            }
            if (!passes[size_t(l.kind)].dispatch(frame, r, c, sizeof(c), (groupsOf + 63) / 64, 1, 1)) return false;
            memoryBarrier(cmd);
        }
        if (cfg.readback) {
            const VkBufferCopy copy{0, 0, candidateBytes};
            vkCmdCopyBuffer(cmd, candidates[slot].buffer, readbacks[slot].buffer, 1, &copy);
            VkMemoryBarrier2 b{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
            b.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            b.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            b.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
            b.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
            VkDependencyInfo d{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            d.memoryBarrierCount = 1;
            d.pMemoryBarriers = &b;
            vkCmdPipelineBarrier2(cmd, &d);
        }
        return true;
    }
};

YuNetVk::YuNetVk() : impl_(std::make_unique<Impl>()) {}
YuNetVk::~YuNetVk() { shutdown(); }

bool YuNetVk::ready() const { return impl_->ready; }
const std::string& YuNetVk::modelDescription() const { return impl_->description; }
VkBuffer YuNetVk::candidateBuffer(uint32_t slot) const
{
    return impl_->ready && slot < impl_->candidates.size() ? impl_->candidates[slot].buffer : VK_NULL_HANDLE;
}
uint64_t YuNetVk::candidateBufferBytes() const { return impl_->candidateBytes; }
uint32_t YuNetVk::candidateCapacity() const { return impl_->cfg.candidateCapacity; }
void YuNetVk::setScoreThreshold(float threshold) { impl_->cfg.scoreThreshold = threshold; }
VkBuffer YuNetVk::inputBuffer() const { return impl_->ready ? impl_->bufferOf(impl_->inputTensor) : VK_NULL_HANDLE; }
VkBuffer YuNetVk::headBuffer(uint32_t scale) const
{
    return impl_->ready && scale < 3 ? impl_->bufferOf(impl_->headTensor[scale]) : VK_NULL_HANDLE;
}
uint64_t YuNetVk::bufferBytes(VkBuffer buffer) const
{
    for (size_t i = 0; i < impl_->buffers.size(); ++i)
        if (impl_->buffers[i].buffer == buffer) return impl_->bufferBytes[i];
    return 0;
}

bool YuNetVk::initialize(gfx::VulkanContext& context, const std::string& shaderDir, const std::filesystem::path& model,
    const YuNetConfig& config, std::string& error)
{
    shutdown();
    Impl& m = *impl_;
    m.context = &context;
    m.cfg = config;
    if (config.maxWidth < 32 || config.maxHeight < 32 || config.maxWidth % 32 || config.maxHeight % 32 || config.ringSlots == 0 ||
        config.candidateCapacity == 0) {
        error = "invalid detector configuration";
        return false;
    }
    std::vector<uint8_t> bytes;
    OnnxModel onnx;
    if (!veyra::beauty::readFileBytes(model, bytes, error) || !veyra::beauty::parseOnnx(bytes, onnx, error)) return false;
    if (!m.buildPlan(onnx, error) || !m.createBuffers(error) || !m.createPipelines(shaderDir, error)) {
        const std::string reason = error;
        shutdown();
        error = reason;
        log::error(kComponent, "face detector initialisation failed: " + reason);
        return false;
    }
    m.ready = true;
    log::info(kComponent, std::format("{}; weights {} KiB; working set {:.1f} MiB at {}x{}", m.description, m.weights.size() * 4 / 1024,
        double(m.workingSet) / (1024.0 * 1024.0), config.maxWidth, config.maxHeight));
    return true;
}

void YuNetVk::shutdown()
{
    Impl& m = *impl_;
    m.release();
    const YuNetConfig keep = m.cfg;
    m.~Impl();
    new (&m) Impl{};
    m.cfg = keep;
}

bool YuNetVk::record(const gfx::CommandFrame& frame, uint32_t slot, const Source& source, uint32_t detWidth, uint32_t detHeight)
{
    return impl_->recordLayers(frame, slot, source, detWidth, detHeight);
}

bool YuNetVk::collect(uint32_t slot, std::vector<FaceBox>& faces, uint32_t* rawCandidates)
{
    Impl& m = *impl_;
    faces.clear();
    if (!m.ready || !m.cfg.readback || slot >= m.cfg.ringSlots || !m.readbacks[slot].mapped) return false;
    const auto* base = static_cast<const uint8_t*>(m.readbacks[slot].mapped);
    uint32_t count = 0;
    std::memcpy(&count, base, 4);
    if (rawCandidates) *rawCandidates = count;
    count = std::min(count, m.cfg.candidateCapacity);
    for (uint32_t i = 0; i < count; ++i) {
        float f[16];
        std::memcpy(f, base + 16 + size_t(i) * 64, 64);
        FaceBox b;
        b.x = f[0]; b.y = f[1]; b.w = f[2]; b.h = f[3];
        for (int k = 0; k < 10; ++k) b.landmarks[size_t(k)] = f[4 + k];
        b.score = f[14];
        std::memcpy(&b.id, &f[15], 4);
        if (std::isfinite(b.x + b.y + b.w + b.h + b.score) && b.w > 0 && b.h > 0) faces.push_back(b);
    }
    nonMaxSuppression(faces, m.cfg.nmsThreshold);
    return true;
}

} // namespace veyra::lnx::beauty
