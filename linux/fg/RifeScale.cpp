// SPDX-License-Identifier: GPL-3.0-only
#include "fg/RifeScale.h"

#include <algorithm>
#include <format>
#include <unordered_map>

namespace veyra::lnx::fg {

using ::veyra::beauty::OnnxModel;
using ::veyra::beauty::OnnxNode;
using ::veyra::beauty::OnnxTensor;

namespace {

struct Graph {
    OnnxModel& m;
    int counter = 0;

    int find(const std::string& name) const
    {
        for (size_t i = 0; i < m.nodes.size(); ++i)
            if (m.nodes[i].name == name) return int(i);
        return -1;
    }
    int producer(const std::string& value) const
    {
        for (size_t i = 0; i < m.nodes.size(); ++i)
            for (const auto& o : m.nodes[i].outputs)
                if (o == value) return int(i);
        return -1;
    }
    // Float values of a constant input (Constant node or initializer), or nullptr.
    std::vector<float>* constant(const std::string& value)
    {
        if (auto it = m.initializers.find(value); it != m.initializers.end())
            return it->second.dataType == 1 ? &it->second.floats : nullptr;
        const int p = producer(value);
        if (p < 0 || m.nodes[size_t(p)].op != "Constant") return nullptr;
        auto& tensors = m.nodes[size_t(p)].tensors;
        auto it = tensors.find("value");
        return it != tensors.end() && it->second.dataType == 1 ? &it->second.floats : nullptr;
    }
    // A private copy of a constant input of node `n` (constants can be shared), scaled.
    bool rescale(OnnxNode& n, size_t input, float factor, size_t first, std::string& error)
    {
        std::vector<float>* values = input < n.inputs.size() ? constant(n.inputs[input]) : nullptr;
        if (!values || values->size() <= first) {
            error = std::format("{} '{}': input {} is not a float constant", n.op, n.name, input);
            return false;
        }
        OnnxTensor t;
        t.name = std::format("veyra_scale_{}", counter++);
        t.dataType = 1;
        t.floats = *values;
        t.dims = {int64_t(t.floats.size())};
        if (t.floats.size() == 1) t.dims.clear();
        for (size_t k = first; k < t.floats.size(); ++k) t.floats[k] *= factor;
        n.inputs[input] = t.name;
        m.initializers[t.name] = std::move(t);
        return true;
    }
    std::string addConstant(std::vector<float> values, std::vector<int64_t> dims)
    {
        OnnxTensor t;
        t.name = std::format("veyra_scale_{}", counter++);
        t.dataType = 1;
        t.floats = std::move(values);
        t.dims = std::move(dims);
        const std::string name = t.name;
        m.initializers[name] = std::move(t);
        return name;
    }
    // Inserts `node` right before index `at`; returns the new node's output name.
    std::string insert(size_t at, OnnxNode node)
    {
        const std::string out = node.outputs.front();
        m.nodes.insert(m.nodes.begin() + long(at), std::move(node));
        return out;
    }
    OnnxNode resizeNode(const std::string& input, float factor, const OnnxNode& like)
    {
        OnnxNode r;
        r.op = "Resize";
        r.name = std::format("/veyra/Resize_{}", counter);
        r.strings = like.strings;
        r.floats = like.floats;
        r.ints = like.ints;
        r.inputs = {input, "", addConstant({1.0f, 1.0f, factor, factor}, {4})};
        r.outputs = {std::format("veyra_resized_{}", counter++)};
        return r;
    }
    OnnxNode mulNode(const std::string& input, float factor)
    {
        OnnxNode n;
        n.op = "Mul";
        n.name = std::format("/veyra/Mul_{}", counter);
        n.inputs = {input, addConstant({factor}, {})};
        n.outputs = {std::format("veyra_scaled_{}", counter++)};
        return n;
    }
    void replaceInput(const std::string& from, const std::string& to, size_t startAt, const std::string& except)
    {
        for (size_t i = startAt; i < m.nodes.size(); ++i) {
            if (m.nodes[i].name == except) continue;
            for (auto& in : m.nodes[i].inputs)
                if (in == from) in = to;
        }
    }
};

} // namespace

bool applyRifeScale(OnnxModel& model, float scale, std::string& error)
{
    if (scale == 1.0f) return true;
    if (!(scale == 0.5f || scale == 0.25f)) { error = "RIFE scale must be 1, 0.5 or 0.25"; return false; }
    Graph g{model};
    int blocks = 0;
    while (g.find(std::format("/block{}/conv0/conv0.0/conv0.0.0/Conv", blocks)) >= 0) ++blocks;
    if (blocks < 2) { error = "not a Practical-RIFE IFNet export (no /blockN convolutions)"; return false; }
    int resampled = 0;
    for (int b = 0; b < blocks; ++b) {
        const int conv = g.find(std::format("/block{}/conv0/conv0.0/conv0.0.0/Conv", b));
        const int down = g.find(std::format("/block{}/Resize", b));
        const int up = g.find(std::format("/block{}/Resize_1", b));
        const int flowMul = g.find(std::format("/block{}/Mul", b));
        // The concat that feeds this block, and its flow input (4 channels from Mul or Add).
        const std::string feed = down >= 0 ? model.nodes[size_t(down)].inputs[0] : model.nodes[size_t(conv)].inputs[0];
        const int concat = g.producer(feed);
        if (concat < 0 || model.nodes[size_t(concat)].op != "Concat") {
            error = std::format("block {}: input is not a Concat", b);
            return false;
        }
        if (b > 0) {
            OnnxNode& cat = model.nodes[size_t(concat)];
            const std::string flowIn = cat.inputs.back();
            const int p = g.producer(flowIn);
            if (p < 0) { error = std::format("block {}: flow input not found", b); return false; }
            if (model.nodes[size_t(p)].op == "Mul") {
                if (!g.rescale(model.nodes[size_t(p)], 1, scale, 0, error)) return false;
            } else if (model.nodes[size_t(p)].op == "Add") {
                const std::string scaled = g.insert(size_t(concat), g.mulNode(flowIn, scale));
                model.nodes[size_t(concat) + 1].inputs.back() = scaled;
            } else {
                error = std::format("block {}: flow input comes from {}", b, model.nodes[size_t(p)].op);
                return false;
            }
        }
        if (down >= 0 && up >= 0 && flowMul >= 0) {
            if (!g.rescale(model.nodes[size_t(g.find(std::format("/block{}/Resize", b)))], 2, scale, 2, error) ||
                !g.rescale(model.nodes[size_t(g.find(std::format("/block{}/Resize_1", b)))], 2, 1.0f / scale, 2, error) ||
                !g.rescale(model.nodes[size_t(g.find(std::format("/block{}/Mul", b)))], 1, 1.0f / scale, 0, error))
                return false;
            ++resampled;
            continue;
        }
        if (down >= 0 || up >= 0 || flowMul >= 0) { error = std::format("block {}: partial resize structure", b); return false; }
        // The block that ran at full resolution: resample its input and output like the others.
        const int like = g.find("/block0/Resize");
        if (like < 0) { error = "no /block0/Resize to copy the resize mode from"; return false; }
        const OnnxNode likeNode = model.nodes[size_t(like)];
        const int convNow = g.find(std::format("/block{}/conv0/conv0.0/conv0.0.0/Conv", b));
        const std::string input = model.nodes[size_t(convNow)].inputs[0];
        const std::string smaller = g.insert(size_t(convNow), g.resizeNode(input, scale, likeNode));
        model.nodes[size_t(convNow) + 1].inputs[0] = smaller;
        const int d2s = g.find(std::format("/block{}/lastconv/lastconv.1/DepthToSpace", b));
        const int split = g.find(std::format("/block{}/Split", b));
        if (d2s < 0 || split < 0 || model.nodes[size_t(split)].outputs.size() != 3) {
            error = std::format("block {}: lastconv / Split not found", b);
            return false;
        }
        const std::string raw = model.nodes[size_t(d2s)].outputs[0];
        const std::string larger = g.insert(size_t(split), g.resizeNode(raw, 1.0f / scale, likeNode));
        model.nodes[size_t(split) + 1].inputs[0] = larger;
        const int splitNow = g.find(std::format("/block{}/Split", b));
        const std::string flow = model.nodes[size_t(splitNow)].outputs[0];
        OnnxNode mul = g.mulNode(flow, 1.0f / scale);
        const std::string mulName = mul.name;
        const std::string scaledFlow = g.insert(size_t(splitNow) + 1, std::move(mul));
        g.replaceInput(flow, scaledFlow, size_t(splitNow) + 2, mulName);
        ++resampled;
    }
    if (resampled != blocks) { error = "not every block was rescaled"; return false; }
    return true;
}

} // namespace veyra::lnx::fg
