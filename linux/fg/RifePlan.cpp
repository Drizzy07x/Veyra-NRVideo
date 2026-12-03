// SPDX-License-Identifier: GPL-3.0-only
#include "fg/RifePlan.h"

#include "fg/OnnxEval.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <map>
#include <set>
#include <unordered_map>

namespace veyra::lnx::fg {

using ::veyra::beauty::OnnxModel;
using ::veyra::beauty::OnnxNode;

bool TensorView::contiguous() const
{
    int64_t expect = 1;
    for (int k = 3; k >= 0; --k) {
        if (dims[k] != 1 && strides[k] != expect) return false;
        expect *= dims[k];
    }
    return true;
}

TensorView TensorView::dense(Space space, uint32_t storage, uint64_t offset, const int64_t d[4])
{
    TensorView v;
    v.space = space;
    v.storage = storage;
    v.offset = offset;
    int64_t s = 1;
    for (int k = 3; k >= 0; --k) {
        v.dims[k] = d[k];
        v.strides[k] = s;
        s *= d[k];
    }
    return v;
}

namespace {

constexpr uint32_t kOcTile = 16;
constexpr uint32_t kNoStorage = std::numeric_limits<uint32_t>::max();

// The views a step reads (its unused `in` slots hold defaults).
template <typename F> void forEachRead(const PlanStep& s, F&& fn)
{
    for (const auto& p : s.source.parts) fn(p);
    if (s.hasWarp) {
        for (const auto& p : s.warpSource.parts) fn(p);
        fn(s.warpFlow);
    }
    if (s.hasUpsample)
        for (const auto& p : s.upSource.parts) fn(p);
    if (s.op == StepOp::Eltwise) {
        fn(s.in[0]);
        if (s.inputCount > 1) fn(s.in[1]);
        if (s.inputCount > 2) fn(s.in[2]);
        if (s.second) fn(s.scale2);
    }
    if ((s.op == StepOp::Conv && s.residual) || s.op == StepOp::GridSample) fn(s.in[1]);
}
template <typename F> void forEachView(PlanStep& s, F&& fn)
{
    for (auto& p : s.source.parts) fn(p);
    if (s.hasWarp) {
        for (auto& p : s.warpSource.parts) fn(p);
        fn(s.warpFlow);
    }
    if (s.hasUpsample)
        for (auto& p : s.upSource.parts) fn(p);
    if (s.op == StepOp::Eltwise) {
        fn(s.in[0]);
        if (s.inputCount > 1) fn(s.in[1]);
        if (s.inputCount > 2) fn(s.in[2]);
        if (s.second) { fn(s.scale2); fn(s.out2); }
    }
    if ((s.op == StepOp::Conv && s.residual) || s.op == StepOp::GridSample) fn(s.in[1]);
    fn(s.out);
}

Operand single(const TensorView& v)
{
    Operand o;
    o.parts.push_back(v);
    std::copy(v.dims, v.dims + 4, o.dims);
    return o;
}

struct Value {
    bool isConst = false;
    CpuTensor constant;
    Operand operand;
};

class Planner {
public:
    Planner(const OnnxModel& model, Plan& plan) : model_(model), plan_(plan) {}
    bool run(uint32_t height, uint32_t width, std::string& error);

private:
    // ---- values
    const Value* find(const std::string& name) const
    {
        const auto it = values_.find(name);
        return it == values_.end() ? nullptr : &it->second;
    }
    bool get(const std::string& name, const Value*& value, std::string& error) const
    {
        value = find(name);
        if (!value) error = std::format("value '{}' is not computed", name);
        return value != nullptr;
    }
    void setConst(const std::string& name, CpuTensor tensor) { Value v; v.isConst = true; v.constant = std::move(tensor); values_[name] = std::move(v); }
    void setOperand(const std::string& name, Operand op) { Value v; v.operand = std::move(op); values_[name] = std::move(v); }

    TensorView newDense(const int64_t dims[4])
    {
        storages_.push_back(uint64_t(dims[0] * dims[1] * dims[2] * dims[3]));
        return TensorView::dense(Space::Arena, uint32_t(storages_.size() - 1), 0, dims);
    }
    // Uploads a folded tensor once and returns its dense view (rank padded to 4 on the left).
    bool constView(const std::string& name, const CpuTensor& t, TensorView& view, std::string& error)
    {
        if (t.dims.size() > 4) { error = std::format("constant '{}' has rank {}", name, t.dims.size()); return false; }
        int64_t d[4]{1, 1, 1, 1};
        for (size_t k = 0; k < t.dims.size(); ++k) d[4 - t.dims.size() + k] = t.dims[k];
        auto it = constOffsets_.find(name);
        if (it == constOffsets_.end()) {
            const uint64_t offset = plan_.constants.size();
            if (t.isInt) for (const auto v : t.i) plan_.constants.push_back(float(v));
            else plan_.constants.insert(plan_.constants.end(), t.f.begin(), t.f.end());
            it = constOffsets_.emplace(name, offset).first;
        }
        view = TensorView::dense(Space::Constants, kNoStorage, it->second, d);
        return true;
    }

    void emit(PlanStep step) { plan_.totalMacs += step.macs; plan_.steps.push_back(std::move(step)); }

    // One dense tensor from the parts of `op` (no step when it already is one view).
    TensorView materialize(const Operand& op, const std::string& name)
    {
        if (op.parts.size() == 1) return op.parts[0];
        const TensorView out = newDense(op.dims);
        int64_t start = 0;
        for (const auto& part : op.parts) {
            PlanStep s;
            s.op = StepOp::Eltwise;
            s.code = EltwiseCode::Copy;
            s.name = name + " (gather)";
            s.in[0] = part;
            s.out = out;
            s.out.offset += uint64_t(start * out.strides[1]);
            s.out.dims[1] = part.dims[1];
            start += part.dims[1];
            emit(s);
        }
        return out;
    }
    TensorView denseCopy(const TensorView& in, const std::string& name)
    {
        PlanStep s;
        s.op = StepOp::Eltwise;
        s.code = EltwiseCode::Copy;
        s.name = name + " (materialise)";
        s.in[0] = in;
        s.out = newDense(in.dims);
        emit(s);
        return s.out;
    }
    bool operandOf(const std::string& name, Operand& op, std::string& error)
    {
        const Value* v = nullptr;
        if (!get(name, v, error)) return false;
        if (!v->isConst) { op = v->operand; return true; }
        TensorView c;
        if (!constView(name, v->constant, c, error)) return false;
        op = single(c);
        return true;
    }
    bool viewOf(const std::string& name, TensorView& view, std::string& error)
    {
        Operand op;
        if (!operandOf(name, op, error)) return false;
        view = materialize(op, name);
        return true;
    }
    Operand bounded(const Operand& op, const std::string& name)
    {
        return op.parts.size() <= Operand::kMaxParts ? op : single(materialize(op, name));
    }
    static void broadcastTo(TensorView& v, const int64_t dims[4])
    {
        for (int k = 0; k < 4; ++k)
            if (v.dims[k] == 1 && dims[k] != 1) { v.dims[k] = dims[k]; v.strides[k] = 0; }
    }
    // Channels [from, from + count) of `op`.
    static Operand channelSlice(const Operand& op, int64_t from, int64_t count)
    {
        Operand out;
        std::copy(op.dims, op.dims + 4, out.dims);
        out.dims[1] = count;
        int64_t start = 0;
        for (const auto& part : op.parts) {
            const int64_t end = start + part.dims[1];
            const int64_t lo = std::max(from, start), hi = std::min(from + count, end);
            if (lo < hi) {
                TensorView v = part;
                v.offset += uint64_t((lo - start) * part.strides[1]);
                v.dims[1] = hi - lo;
                out.parts.push_back(v);
            }
            start = end;
        }
        return out;
    }

    size_t uses(const std::string& name) const
    {
        const auto it = consumers_.find(name);
        size_t n = it == consumers_.end() ? 0 : it->second.size();
        for (const auto& o : model_.outputs) if (o.name == name) ++n;
        return n;
    }
    const OnnxNode* soleConsumer(const std::string& name, size_t& index) const
    {
        if (uses(name) != 1) return nullptr;
        const auto it = consumers_.find(name);
        if (it == consumers_.end()) return nullptr;
        index = it->second.front();
        return &model_.nodes[index];
    }
    const OnnxNode* producer(const std::string& name) const
    {
        const auto it = producers_.find(name);
        return it == producers_.end() ? nullptr : &model_.nodes[it->second];
    }

    void packWeights(const CpuTensor& w, bool transposed, uint64_t& offset, uint32_t& outChannels, uint32_t& inChannels)
    {
        // Conv: [M][C][K][K]; ConvTranspose: [C][M][K][K]. Packed: [ceil(M/16)][C][K][K][16].
        const int64_t m = transposed ? w.dims[1] : w.dims[0], c = transposed ? w.dims[0] : w.dims[1];
        const int64_t k = w.dims[2];
        const int64_t groups = (m + kOcTile - 1) / kOcTile;
        plan_.constants.resize((plan_.constants.size() + 3) / 4 * 4, 0.0f);   // read as float4
        offset = plan_.constants.size();
        plan_.constants.resize(plan_.constants.size() + size_t(groups * c * k * k * kOcTile), 0.0f);
        float* dst = plan_.constants.data() + offset;
        for (int64_t om = 0; om < m; ++om)
            for (int64_t ic = 0; ic < c; ++ic)
                for (int64_t t = 0; t < k * k; ++t) {
                    const size_t src = transposed ? size_t((ic * m + om) * k * k + t) : size_t((om * c + ic) * k * k + t);
                    dst[size_t((((om / kOcTile) * c + ic) * k * k + t) * kOcTile + om % kOcTile)] = w.f[src];
                }
        outChannels = uint32_t(m);
        inChannels = uint32_t(c);
    }
    uint64_t pushFloats(const std::vector<float>& v)
    {
        const uint64_t offset = plan_.constants.size();
        plan_.constants.insert(plan_.constants.end(), v.begin(), v.end());
        return offset;
    }

    bool convAttributes(const OnnxNode& n, uint32_t& kernel, uint32_t& stride, uint32_t& pad, std::string& error) const
    {
        const auto& ints = n.ints;
        auto list = [&](const char* key, std::vector<int64_t> fallback) { return ints.count(key) ? ints.at(key) : fallback; };
        const auto pads = list("pads", {0, 0, 0, 0}), strides = list("strides", {1, 1}), dil = list("dilations", {1, 1});
        const auto ks = list("kernel_shape", {});
        if (n.intOr("group", 1) != 1 || dil[0] != 1 || dil[1] != 1 || strides[0] != strides[1] ||
            pads.size() != 4 || pads[0] != pads[1] || pads[0] != pads[2] || pads[0] != pads[3] ||
            (n.strings.count("auto_pad") && n.strings.at("auto_pad") != "NOTSET") || ints.count("output_padding") ||
            ints.count("output_shape")) {
            error = std::format("{} '{}': only square, symmetric, ungrouped, undilated kernels are planned", n.op, n.name);
            return false;
        }
        stride = uint32_t(strides[0]);
        pad = uint32_t(pads[0]);
        kernel = ks.empty() ? 0 : uint32_t(ks[0]);
        return true;
    }

    bool matchFlowGrid(const OnnxNode& gridSample, int64_t n, int64_t ho, int64_t wo, bool align, PlanStep& s, std::string& error);
    bool planConv(size_t index, std::string& error);
    bool planNode(size_t index, std::string& error);
    void eliminateDeadSteps();
    void foldWarps();
    void foldUpsamples();
    bool allocate(std::string& error);

    const OnnxModel& model_;
    Plan& plan_;
    std::unordered_map<std::string, Value> values_;
    std::unordered_map<std::string, std::vector<size_t>> consumers_;
    std::unordered_map<std::string, size_t> producers_;
    std::unordered_map<std::string, uint64_t> constOffsets_;
    std::set<size_t> absorbed_;
    std::set<std::string> perImage_;   // batch-2 values whose batch n depends only on picture n
    std::vector<uint64_t> storages_;   // arena regions (elements), before reuse
    std::vector<uint32_t> storageOf_;  // per step: its output's region before placement
};

bool Planner::planConv(size_t index, std::string& error)
{
    const OnnxNode& n = model_.nodes[index];
    const bool transposed = n.op == "ConvTranspose";
    const Value *w = nullptr, *b = nullptr;
    if (n.inputs.size() < 2 || !get(n.inputs[1], w, error)) return false;
    if (n.inputs.size() > 2 && !n.inputs[2].empty() && !get(n.inputs[2], b, error)) return false;
    if (!w->isConst || (b && !b->isConst) || w->constant.dims.size() != 4 || w->constant.isInt ||
        w->constant.dims[2] != w->constant.dims[3]) {
        error = std::format("{} '{}': expects constant 4-D square weights", n.op, n.name);
        return false;
    }
    PlanStep s;
    s.op = transposed ? StepOp::Deconv : StepOp::Conv;
    Operand x;
    if (!operandOf(n.inputs[0], x, error)) return false;
    s.source = bounded(x, n.name);
    if (!convAttributes(n, s.kernel, s.stride, s.pad, error)) return false;
    if (!s.kernel) s.kernel = uint32_t(w->constant.dims[2]);
    if (s.kernel != uint32_t(w->constant.dims[2])) { error = std::format("{} '{}': kernel_shape mismatch", n.op, n.name); return false; }
    uint32_t outC = 0, inC = 0;
    packWeights(w->constant, transposed, s.weightOffset, outC, inC);
    if (int64_t(inC) != x.dims[1]) { error = std::format("{} '{}': {} input channels for {} weights", n.op, n.name, x.dims[1], inC); return false; }
    std::vector<float> bias(outC, 0.0f);
    if (b) bias = b->constant.f;
    if (bias.size() != outC) { error = std::format("{} '{}': bias size", n.op, n.name); return false; }
    s.biasOffset = pushFloats(bias);
    const int64_t h = x.dims[2], wd = x.dims[3], k = s.kernel, st = s.stride, p = s.pad;
    int64_t od[4]{x.dims[0], int64_t(outC), 0, 0};
    if (transposed) { od[2] = st * (h - 1) + k - 2 * p; od[3] = st * (wd - 1) + k - 2 * p; }
    else { od[2] = (h + 2 * p - k) / st + 1; od[3] = (wd + 2 * p - k) / st + 1; }
    if (od[2] <= 0 || od[3] <= 0) { error = std::format("{} '{}': empty output", n.op, n.name); return false; }
    s.macs = transposed ? uint64_t(x.dims[0] * x.dims[1] * h * wd) * outC * k * k : uint64_t(od[0] * od[1] * od[2] * od[3]) * inC * k * k;
    s.name = n.name;
    s.encoder = perImage_.count(n.inputs[0]) && x.dims[0] == 2 && x.parts.size() == 1;
    std::string result = n.outputs[0];

    size_t ci = 0;
    if (!transposed) {
        // Mul(per-channel beta) -> Add(residual).
        const OnnxNode* mul = soleConsumer(result, ci);
        if (mul && mul->op == "Mul" && mul->inputs.size() == 2) {
            const std::string& other = mul->inputs[0] == result ? mul->inputs[1] : mul->inputs[0];
            const Value* beta = find(other);
            size_t ai = 0;
            const OnnxNode* add = nullptr;
            if (beta && beta->isConst && beta->constant.count() == outC && !beta->constant.isInt &&
                (add = soleConsumer(mul->outputs[0], ai)) && add->op == "Add" && add->inputs.size() == 2) {
                const std::string& resName = add->inputs[0] == mul->outputs[0] ? add->inputs[1] : add->inputs[0];
                const Value* res = find(resName);
                if (res && !res->isConst && std::equal(res->operand.dims, res->operand.dims + 4, od)) {
                    s.residual = true;
                    s.in[1] = materialize(res->operand, resName);
                    s.betaOffset = pushFloats(beta->constant.f);
                    absorbed_.insert(ci);
                    absorbed_.insert(ai);
                    result = add->outputs[0];
                    s.name = add->name;
                }
            }
        }
    } else {
        const OnnxNode* d2s = soleConsumer(result, ci);
        if (d2s && d2s->op == "DepthToSpace" && d2s->intOr("blocksize", 0) == 2 && d2s->strings.count("mode") &&
            d2s->strings.at("mode") == "CRD" && outC % 4 == 0) {
            s.depthToSpace = true;
            absorbed_.insert(ci);
            result = d2s->outputs[0];
            s.name = d2s->name;
            od[1] = outC / 4;
            od[2] *= 2;
            od[3] *= 2;
        }
    }
    const OnnxNode* relu = s.depthToSpace ? nullptr : soleConsumer(result, ci);
    if (relu && relu->op == "LeakyRelu") {
        s.leaky = true;
        s.alpha = relu->floats.count("alpha") ? relu->floats.at("alpha").front() : 0.01f;
        absorbed_.insert(ci);
        result = relu->outputs[0];
        s.name = relu->name;
    }
    if (s.encoder && s.residual) s.encoder = false;   // a residual from elsewhere: not per picture
    s.out = newDense(od);
    if (s.encoder) perImage_.insert(result);
    setOperand(result, single(s.out));
    emit(std::move(s));
    return true;
}

// GridSample(x, Transpose(base + flow * scale, [0, 2, 3, 1])) with `base` the
// normalised pixel-centre grid of the output size: the step reads the flow.
bool Planner::matchFlowGrid(const OnnxNode& gs, int64_t n, int64_t ho, int64_t wo, bool align, PlanStep& s, std::string& error)
{
    const OnnxNode* t = producer(gs.inputs[1]);
    if (!t || t->op != "Transpose" || !t->ints.count("perm") || t->ints.at("perm") != std::vector<int64_t>{0, 2, 3, 1}) return false;
    const OnnxNode* add = producer(t->inputs[0]);
    if (!add || add->op != "Add" || add->inputs.size() != 2) return false;
    const Value* a = find(add->inputs[0]);
    const Value* b = find(add->inputs[1]);
    if (!a || !b || a->isConst == b->isConst) return false;
    const Value* base = a->isConst ? a : b;
    const std::string dynamicName = a->isConst ? add->inputs[1] : add->inputs[0];
    const CpuTensor& c = base->constant;
    if (c.isInt || c.dims.size() != 4 || (c.dims[0] != 1 && c.dims[0] != n) || c.dims[1] != 2 || c.dims[2] != ho || c.dims[3] != wo)
        return false;
    auto expected = [&](int64_t i, int64_t len) {
        return align ? (len > 1 ? -1.0 + 2.0 * double(i) / double(len - 1) : 0.0) : (2.0 * double(i) + 1.0) / double(len) - 1.0;
    };
    for (int64_t bn = 0; bn < c.dims[0]; ++bn)
        for (int64_t y = 0; y < ho; ++y)
            for (int64_t x = 0; x < wo; ++x) {
                const size_t i = size_t(((bn * 2) * ho + y) * wo + x);
                if (std::abs(c.f[i] - expected(x, wo)) > 1e-5 || std::abs(c.f[i + size_t(ho * wo)] - expected(y, ho)) > 1e-5) return false;
            }
    std::string flowName = dynamicName;
    float sx = 1.0f, sy = 1.0f;
    if (const OnnxNode* mul = producer(dynamicName); mul && mul->op == "Mul" && mul->inputs.size() == 2) {
        const Value* m0 = find(mul->inputs[0]);
        const Value* m1 = find(mul->inputs[1]);
        if (m0 && m1 && m0->isConst != m1->isConst) {
            const CpuTensor& k = (m0->isConst ? m0 : m1)->constant;
            const bool perChannel = k.count() == 2 && k.dims.size() == 4 && k.dims[1] == 2;
            if (!k.isInt && (k.count() == 1 || perChannel)) {
                sx = k.f[0];
                sy = k.f[k.count() == 2 ? 1 : 0];
                flowName = m0->isConst ? mul->inputs[1] : mul->inputs[0];
            }
        }
    }
    const Value* flow = find(flowName);
    if (!flow || flow->isConst) return false;
    const auto& fd = flow->operand.dims;
    if (fd[0] != n || fd[1] != 2 || fd[2] != ho || fd[3] != wo) return false;
    if (!viewOf(flowName, s.in[1], error)) return false;
    s.flowGrid = true;
    s.scaleX = sx;
    s.scaleY = sy;
    return true;
}

bool Planner::planNode(size_t index, std::string& error)
{
    const OnnxNode& n = model_.nodes[index];
    const std::string& op = n.op;
    // Constant folding: every present input is constant (Shape only needs dims).
    bool allConst = true;
    for (const auto& name : n.inputs) {
        if (name.empty()) continue;
        const Value* v = nullptr;
        if (!get(name, v, error)) return false;
        if (!v->isConst) allConst = false;
    }
    if (op == "Shape" && !allConst) {
        const Value* v = find(n.inputs[0]);
        CpuTensor fake;
        fake.dims.assign(v->operand.dims, v->operand.dims + 4);
        std::vector<CpuTensor> outs;
        std::vector<const CpuTensor*> in{&fake};
        if (!evalNode(n, in, outs, error)) return false;
        setConst(n.outputs[0], std::move(outs[0]));
        return true;
    }
    if (allConst) {
        std::vector<const CpuTensor*> in;
        for (const auto& name : n.inputs) in.push_back(name.empty() ? nullptr : &find(name)->constant);
        std::vector<CpuTensor> outs;
        if (!evalNode(n, in, outs, error)) { error = std::format("{} '{}': {}", op, n.name, error); return false; }
        for (size_t k = 0; k < n.outputs.size(); ++k) setConst(n.outputs[k], std::move(outs[k]));
        return true;
    }

    auto constInts = [&](size_t i, std::vector<int64_t>& out) {
        if (i >= n.inputs.size() || n.inputs[i].empty()) return false;
        const Value* v = find(n.inputs[i]);
        if (!v || !v->isConst) return false;
        out = v->constant.isInt ? v->constant.i : std::vector<int64_t>(v->constant.f.begin(), v->constant.f.end());
        return true;
    };
    auto axisOf = [&](int64_t fallback) { const int64_t a = n.intOr("axis", fallback); return a < 0 ? a + 4 : a; };

    if (op == "Conv" || op == "ConvTranspose") return planConv(index, error);

    Operand x;
    if (!operandOf(n.inputs[0], x, error)) return false;

    if (op == "Identity") { setOperand(n.outputs[0], x); return true; }
    if (op == "Reshape") {
        std::vector<int64_t> shape;
        if (!constInts(1, shape)) { error = "Reshape: shape must be constant"; return false; }
        int64_t known = 1, infer = -1;
        for (size_t k = 0; k < shape.size(); ++k) {
            if (shape[k] == 0 && n.intOr("allowzero", 0) == 0) shape[k] = k < 4 ? x.dims[k] : 0;
            if (shape[k] == -1) infer = int64_t(k); else known *= shape[k];
        }
        const uint64_t total = uint64_t(x.dims[0] * x.dims[1] * x.dims[2] * x.dims[3]);
        if (infer >= 0) shape[size_t(infer)] = known ? int64_t(total) / known : 0;
        if (shape.size() != 4) { error = std::format("Reshape '{}': picture tensors stay 4-D (got rank {})", n.name, shape.size()); return false; }
        const int64_t d[4]{shape[0], shape[1], shape[2], shape[3]};
        if (uint64_t(d[0] * d[1] * d[2] * d[3]) != total) { error = std::format("Reshape '{}': element count", n.name); return false; }
        if (x.parts.size() == 1 && x.parts[0].contiguous()) {
            TensorView v = TensorView::dense(x.parts[0].space, x.parts[0].storage, x.parts[0].offset, d);
            // The two input pictures as a batch: [1, 6, H, W] of the input -> [2, 3, H, W].
            if (x.parts[0].space == Space::Input && x.parts[0].offset == 0 && x.dims[0] == 1 && x.dims[1] == 6 && d[0] == 2 && d[1] == 3)
                perImage_.insert(n.outputs[0]);
            setOperand(n.outputs[0], single(v));
            return true;
        }
        if (d[0] == 1 && d[1] == x.dims[0] * x.dims[1] && d[2] == x.dims[2] && d[3] == x.dims[3]) {
            // [N, C, H, W] -> [1, N * C, H, W]: the batches become consecutive channel ranges.
            Operand o;
            std::copy(d, d + 4, o.dims);
            for (int64_t b = 0; b < x.dims[0]; ++b)
                for (TensorView v : x.parts) {
                    v.offset += uint64_t(b * v.strides[0]);
                    v.dims[0] = 1;
                    o.parts.push_back(v);
                }
            setOperand(n.outputs[0], bounded(o, n.name));
            return true;
        }
        const TensorView src = denseCopy(materialize(x, n.name), n.name);
        setOperand(n.outputs[0], single(TensorView::dense(src.space, src.storage, src.offset, d)));
        return true;
    }
    if (op == "Split") {
        const int64_t axis = axisOf(0);
        std::vector<int64_t> parts;
        if (!constInts(1, parts)) {
            if (n.ints.count("split")) parts = n.ints.at("split");
            else parts.assign(n.outputs.size(), x.dims[axis] / int64_t(n.outputs.size()));
        }
        int64_t start = 0;
        const TensorView whole = axis == 1 ? TensorView{} : materialize(x, n.name);
        for (size_t k = 0; k < n.outputs.size(); ++k) {
            if (axis == 1) {
                setOperand(n.outputs[k], channelSlice(x, start, parts[k]));
            } else {
                TensorView v = whole;
                v.offset += uint64_t(start * whole.strides[axis]);
                v.dims[axis] = parts[k];
                setOperand(n.outputs[k], single(v));
            }
            start += parts[k];
        }
        if (start != x.dims[axis]) { error = std::format("Split '{}': parts do not cover the axis", n.name); return false; }
        return true;
    }
    if (op == "Concat") {
        const int64_t axis = axisOf(0);
        std::vector<Operand> inputs;
        int64_t d[4]{0, 0, 0, 0};
        for (const auto& name : n.inputs) {
            Operand o;
            if (!operandOf(name, o, error)) return false;
            if (inputs.empty()) std::copy(o.dims, o.dims + 4, d), d[axis] = 0;
            d[axis] += o.dims[axis];
            inputs.push_back(std::move(o));
        }
        if (axis == 1) {
            Operand o;
            std::copy(d, d + 4, o.dims);
            for (const auto& in : inputs) o.parts.insert(o.parts.end(), in.parts.begin(), in.parts.end());
            setOperand(n.outputs[0], bounded(o, n.name));
            return true;
        }
        const TensorView out = newDense(d);
        int64_t start = 0;
        for (const auto& in : inputs) {
            PlanStep s;
            s.op = StepOp::Eltwise;
            s.code = EltwiseCode::Copy;
            s.name = n.name;
            s.in[0] = materialize(in, n.name);
            s.out = out;
            s.out.offset += uint64_t(start * out.strides[axis]);
            s.out.dims[axis] = in.dims[axis];
            start += in.dims[axis];
            emit(s);
        }
        setOperand(n.outputs[0], single(out));
        return true;
    }

    const TensorView xv = materialize(x, n.name);
    if (op == "Transpose") {
        std::vector<int64_t> perm = n.ints.count("perm") ? n.ints.at("perm") : std::vector<int64_t>{3, 2, 1, 0};
        if (perm.size() != 4) { error = "Transpose: rank"; return false; }
        TensorView v = xv;
        for (int k = 0; k < 4; ++k) { v.dims[k] = xv.dims[perm[size_t(k)]]; v.strides[k] = xv.strides[perm[size_t(k)]]; }
        setOperand(n.outputs[0], single(v));
        return true;
    }
    if (op == "Slice") {
        std::vector<int64_t> starts, ends, axes, steps;
        if (!constInts(1, starts) || !constInts(2, ends)) { error = "Slice: bounds must be constant"; return false; }
        if (!constInts(3, axes)) { axes.resize(starts.size()); for (size_t k = 0; k < axes.size(); ++k) axes[k] = int64_t(k); }
        if (!constInts(4, steps)) steps.assign(starts.size(), 1);
        TensorView v = xv;
        for (size_t k = 0; k < starts.size(); ++k) {
            const int64_t a = axes[k] < 0 ? axes[k] + 4 : axes[k], len = xv.dims[a];
            if (steps[k] < 1) { error = "Slice: only positive steps on picture tensors"; return false; }
            const int64_t s = std::clamp<int64_t>(starts[k] < 0 ? starts[k] + len : starts[k], 0, len);
            const int64_t e = std::clamp<int64_t>(ends[k] < 0 ? ends[k] + len : ends[k], 0, len);
            v.offset += uint64_t(s * xv.strides[a]);
            v.dims[a] = std::max<int64_t>(0, (e - s + steps[k] - 1) / steps[k]);
            v.strides[a] = xv.strides[a] * steps[k];
        }
        setOperand(n.outputs[0], single(v));
        return true;
    }
    if (op == "Pad") {
        std::vector<int64_t> pads;
        if (!constInts(1, pads) || pads.size() != 8) { error = "Pad: pads must be constant"; return false; }
        const auto mode = n.strings.count("mode") ? n.strings.at("mode") : std::string("constant");
        TensorView v = xv;
        for (int k = 0; k < 4; ++k) {
            const int64_t b = pads[size_t(k)], e = pads[size_t(k) + 4];
            if (b == 0 && e == 0) continue;
            if (mode != "constant" || b > 0 || e > 0) {
                error = std::format("Pad '{}' would pad a picture tensor ({} mode): give the model an input size it does not pad", n.name, mode);
                return false;
            }
            v.offset += uint64_t(-b * xv.strides[k]);
            v.dims[k] += b + e;
        }
        setOperand(n.outputs[0], single(v));
        return true;
    }
    if (op == "Mul" && n.inputs.size() == 2) {
        // Mul(x, constant) -> Add(., y): one step a * b + c; a later Mul(that sum, constant)
        // becomes its second output.
        const Value* m0 = find(n.inputs[0]);
        const Value* m1 = find(n.inputs[1]);
        size_t ai = 0;
        const OnnxNode* add = soleConsumer(n.outputs[0], ai);
        if (m0 && m1 && m0->isConst != m1->isConst && add && add->op == "Add" && add->inputs.size() == 2) {
            const std::string& yName = add->inputs[0] == n.outputs[0] ? add->inputs[1] : add->inputs[0];
            const Value* y = find(yName);
            if (y && !y->isConst) {
                PlanStep s;
                s.op = StepOp::Eltwise;
                s.code = EltwiseCode::MulAdd;
                s.name = add->name;
                s.inputCount = 3;
                if (!viewOf(m0->isConst ? n.inputs[1] : n.inputs[0], s.in[0], error) ||
                    !viewOf(m0->isConst ? n.inputs[0] : n.inputs[1], s.in[1], error) || !viewOf(yName, s.in[2], error))
                    return false;
                int64_t d[4];
                for (int k = 0; k < 4; ++k) {
                    d[k] = std::max({s.in[0].dims[k], s.in[1].dims[k], s.in[2].dims[k]});
                    for (int j = 0; j < 3; ++j)
                        if (s.in[j].dims[k] != 1 && s.in[j].dims[k] != d[k]) { error = std::format("MulAdd '{}': shapes do not broadcast", add->name); return false; }
                }
                for (auto& v : s.in) broadcastTo(v, d);
                s.out = newDense(d);
                absorbed_.insert(ai);
                const auto users = consumers_.find(add->outputs[0]);
                if (users != consumers_.end())
                    for (const size_t j : users->second) {
                        const OnnxNode& m2 = model_.nodes[j];
                        if (m2.op != "Mul" || m2.inputs.size() != 2 || absorbed_.count(j)) continue;
                        const std::string& kName = m2.inputs[0] == add->outputs[0] ? m2.inputs[1] : m2.inputs[0];
                        const Value* k = find(kName);
                        if (!k || !k->isConst || !constView(kName, k->constant, s.scale2, error)) continue;
                        bool fits = true;
                        for (int q = 0; q < 4; ++q) fits = fits && (s.scale2.dims[q] == 1 || s.scale2.dims[q] == d[q]);
                        if (!fits) continue;
                        broadcastTo(s.scale2, d);
                        s.second = true;
                        s.out2 = newDense(d);
                        absorbed_.insert(j);
                        setOperand(m2.outputs[0], single(s.out2));
                        break;
                    }
                setOperand(add->outputs[0], single(s.out));
                emit(s);
                return true;
            }
        }
    }
    if (op == "Add" || op == "Sub" || op == "Mul" || op == "Div") {
        PlanStep s;
        s.op = StepOp::Eltwise;
        s.code = op == "Add" ? EltwiseCode::Add : op == "Sub" ? EltwiseCode::Sub : op == "Mul" ? EltwiseCode::Mul : EltwiseCode::Div;
        s.name = n.name;
        s.inputCount = 2;
        if (!viewOf(n.inputs[0], s.in[0], error) || !viewOf(n.inputs[1], s.in[1], error)) return false;
        int64_t d[4];
        for (int k = 0; k < 4; ++k) {
            const int64_t a = s.in[0].dims[k], b = s.in[1].dims[k];
            if (a != b && a != 1 && b != 1) { error = std::format("{} '{}': shapes do not broadcast", op, n.name); return false; }
            d[k] = std::max(a, b);
        }
        broadcastTo(s.in[0], d);
        broadcastTo(s.in[1], d);
        s.out = newDense(d);
        setOperand(n.outputs[0], single(s.out));
        emit(s);
        return true;
    }
    if (op == "LeakyRelu" || op == "Sigmoid" || op == "Neg" || op == "Reciprocal" || op == "Relu") {
        PlanStep s;
        s.op = StepOp::Eltwise;
        s.code = op == "LeakyRelu" ? EltwiseCode::LeakyRelu : op == "Sigmoid" ? EltwiseCode::Sigmoid
               : op == "Neg" ? EltwiseCode::Neg : op == "Relu" ? EltwiseCode::Relu : EltwiseCode::Reciprocal;
        s.alpha = n.floats.count("alpha") ? n.floats.at("alpha").front() : 0.01f;
        s.name = n.name;
        s.in[0] = xv;
        s.out = newDense(xv.dims);
        setOperand(n.outputs[0], single(s.out));
        emit(s);
        return true;
    }
    if (op == "DepthToSpace") {
        const int64_t b = n.intOr("blocksize", 0);
        if (b < 1 || xv.dims[1] % (b * b)) { error = "DepthToSpace: shape"; return false; }
        PlanStep s;
        s.op = StepOp::Eltwise;
        s.code = n.strings.count("mode") && n.strings.at("mode") == "CRD" ? EltwiseCode::DepthToSpaceCrd : EltwiseCode::DepthToSpaceDcr;
        s.blocksize = uint32_t(b);
        s.name = n.name;
        s.in[0] = xv;
        const int64_t d[4]{xv.dims[0], xv.dims[1] / (b * b), xv.dims[2] * b, xv.dims[3] * b};
        s.out = newDense(d);
        setOperand(n.outputs[0], single(s.out));
        emit(s);
        return true;
    }
    error = std::format("{} '{}' on a picture-dependent tensor is not planned", op, n.name);
    return false;
}

// A flow-grid GridSample whose output only downscaling Resize steps read (through channel
// parts with the batch fixed) is not run: those Resize steps sample the warp themselves at
// the points they need, instead of reading a full-resolution warped copy.
void Planner::foldWarps()
{
    std::vector<bool> drop(plan_.steps.size(), false);
    for (size_t i = 0; i < plan_.steps.size(); ++i) {
        const PlanStep& g = plan_.steps[i];
        if (g.op != StepOp::GridSample || !g.flowGrid || g.out.space != Space::Arena || g.source.parts.size() > 4) continue;
        const uint32_t storage = g.out.storage;
        std::vector<size_t> readers;
        bool foldable = true;
        for (size_t j = 0; j < plan_.steps.size() && foldable; ++j) {
            if (j == i || drop[j]) continue;
            const PlanStep& r = plan_.steps[j];
            bool reads = false;
            forEachRead(r, [&](const TensorView& v) { reads = reads || (v.space == Space::Arena && v.storage == storage); });
            if (r.out.space == Space::Arena && r.out.storage == storage) foldable = false;   // another writer
            if (!reads) continue;
            if (j < i || r.op != StepOp::Resize || r.hasWarp || r.alignCorners || r.scaleX >= 1.0f || r.scaleY >= 1.0f) { foldable = false; break; }
            for (const auto& p : r.source.parts)
                if (p.space == Space::Arena && p.storage == storage && p.dims[0] != 1) foldable = false;
            readers.push_back(j);
        }
        if (!foldable || readers.empty()) continue;
        const int64_t plane = g.out.dims[2] * g.out.dims[3], batch = g.out.dims[1] * plane;
        for (const size_t j : readers) {
            PlanStep& r = plan_.steps[j];
            for (auto& p : r.source.parts) {
                if (p.space != Space::Arena || p.storage != storage) continue;
                const int64_t rel = int64_t(p.offset) - int64_t(g.out.offset);
                const int64_t n = rel / batch, c = (rel % batch) / plane;
                p.space = Space::Warp;
                p.storage = 0;
                p.offset = uint64_t(n << 16 | c);
            }
            r.hasWarp = true;
            r.warpSource = g.source;
            r.warpFlow = g.in[1];
            r.warpScaleX = g.scaleX;
            r.warpScaleY = g.scaleY;
            r.warpAlign = g.alignCorners;
            r.warpBorder = g.border;
        }
        drop[i] = true;
    }
    std::vector<PlanStep> kept;
    for (size_t i = 0; i < plan_.steps.size(); ++i)
        if (!drop[i]) kept.push_back(std::move(plan_.steps[i]));
    plan_.steps = std::move(kept);
}

// An upsampling Resize (a flow block's output brought to full resolution) whose channels
// from `keep` on are only read by downscaling Resize steps: it writes channels [0, keep)
// only (the flow, which element-wise steps need at full resolution), and the downscaling
// steps sample the other channels from the low-resolution source themselves.
void Planner::foldUpsamples()
{
    for (size_t i = 0; i < plan_.steps.size(); ++i) {
        PlanStep& u = plan_.steps[i];
        if (u.op != StepOp::Resize || u.hasWarp || u.alignCorners || u.scaleX <= 1.0f || u.scaleY <= 1.0f || u.out.space != Space::Arena ||
            u.out.dims[0] != 1 || u.source.parts.size() > 4)
            continue;
        const uint32_t storage = u.out.storage;
        const int64_t plane = u.out.dims[2] * u.out.dims[3], channels = u.out.dims[1];
        int64_t keep = 0;   // channels other steps read: [0, keep)
        std::vector<size_t> lazy;
        bool foldable = true;
        for (size_t j = 0; j < plan_.steps.size() && foldable; ++j) {
            if (j == i) continue;
            const PlanStep& r = plan_.steps[j];
            if (r.out.space == Space::Arena && r.out.storage == storage) { foldable = false; break; }
            const bool downscale = r.op == StepOp::Resize && !r.alignCorners && r.scaleX < 1.0f && r.scaleY < 1.0f && !r.hasUpsample;
            bool any = false;
            forEachRead(r, [&](const TensorView& v) {
                if (v.space != Space::Arena || v.storage != storage) return;
                any = true;
                const int64_t c0 = int64_t(v.offset - u.out.offset) / plane;
                bool viaPart = false;
                for (const auto& p : r.source.parts) viaPart = viaPart || (&p == &v);
                if (!(downscale && viaPart)) keep = std::max(keep, c0 + v.dims[1]);
            });
            if (any && j < i) foldable = false;
            if (any && downscale) lazy.push_back(j);
        }
        if (!foldable || lazy.empty() || keep >= channels) continue;
        // Readers below `keep` stay on the written tensor; parts from `keep` on are computed on read.
        bool used = false;
        for (const size_t j : lazy) {
            PlanStep& r = plan_.steps[j];
            Operand rebuilt;
            std::copy(r.source.dims, r.source.dims + 4, rebuilt.dims);
            for (const auto& p : r.source.parts) {
                if (p.space != Space::Arena || p.storage != storage) { rebuilt.parts.push_back(p); continue; }
                const int64_t c0 = int64_t(p.offset - u.out.offset) / plane;
                if (c0 + p.dims[1] <= keep) { rebuilt.parts.push_back(p); continue; }
                if (c0 < keep) { foldable = false; break; }
                TensorView v = p;
                v.space = Space::Upsample;
                v.storage = 0;
                v.offset = uint64_t(c0);
                rebuilt.parts.push_back(v);
                used = true;
            }
            if (!foldable) break;
            r.source = rebuilt;
            r.hasUpsample = true;
            r.upSource = u.source;
            r.upScaleX = u.scaleX;
            r.upScaleY = u.scaleY;
        }
        if (!foldable || !used) continue;   // (a partial rewrite cannot happen: c0 < keep stops before any change in practice)
        if (keep == 0) {
            u.out.dims[1] = 0;   // nothing else reads it: drop the step below
        } else {
            u.source = channelSlice(u.source, 0, keep);
            u.out.dims[1] = keep;
        }
    }
    std::erase_if(plan_.steps, [](const PlanStep& s) { return s.op == StepOp::Resize && s.out.dims[1] == 0; });
}

void Planner::eliminateDeadSteps()
{
    std::set<uint32_t> live;
    std::vector<bool> keep(plan_.steps.size(), false);
    auto read = [&](const TensorView& v) { if (v.space == Space::Arena) live.insert(v.storage); };
    for (size_t i = plan_.steps.size(); i-- > 0;) {
        const PlanStep& s = plan_.steps[i];
        if (s.out.space == Space::Output || (s.out.space == Space::Arena && live.count(s.out.storage)) ||
            (s.second && live.count(s.out2.storage))) {
            keep[i] = true;
            forEachRead(s, read);
        }
    }
    std::vector<PlanStep> kept;
    plan_.totalMacs = 0;
    for (size_t i = 0; i < plan_.steps.size(); ++i)
        if (keep[i]) { plan_.totalMacs += plan_.steps[i].macs; kept.push_back(std::move(plan_.steps[i])); }
    plan_.steps = std::move(kept);
}

bool Planner::allocate(std::string& error)
{
    const size_t count = storages_.size();
    constexpr size_t kNever = std::numeric_limits<size_t>::max();
    std::vector<size_t> first(count, kNever), last(count, 0);
    auto touch = [&](const TensorView& v, size_t step) {
        if (v.space != Space::Arena) return;
        first[v.storage] = std::min(first[v.storage], step);
        last[v.storage] = std::max(last[v.storage], step);
    };
    storageOf_.assign(plan_.steps.size(), 0);
    for (size_t i = 0; i < plan_.steps.size(); ++i) {
        forEachView(plan_.steps[i], [&](const TensorView& v) { touch(v, i); });
        storageOf_[i] = plan_.steps[i].out.storage;   // before placement renumbers it
    }
    // Encoder outputs read by later steps live across runs (EncoderReuse): their own region,
    // never shared with any other tensor.
    std::set<uint32_t> carried;
    for (const auto& s : plan_.steps)
        if (!s.encoder)
            forEachRead(s, [&](const TensorView& v) {
                if (v.space != Space::Arena) return;
                for (const auto& e : plan_.steps)
                    if (e.encoder && e.out.space == Space::Arena && e.out.storage == v.storage) carried.insert(v.storage);
            });
    for (const uint32_t v : carried) last[v] = kNever;
    std::vector<uint32_t> physical(count, 0);
    std::vector<uint64_t> sizes;
    std::multimap<uint64_t, uint32_t> free;
    std::vector<std::vector<uint32_t>> startAt(plan_.steps.size()), endAt(plan_.steps.size());
    for (uint32_t v = 0; v < count; ++v) {
        if (first[v] == kNever) continue;
        startAt[first[v]].push_back(v);
        if (last[v] != kNever) endAt[last[v]].push_back(v);
    }
    for (size_t s = 0; s < plan_.steps.size(); ++s) {
        for (const uint32_t v : startAt[s]) {
            const uint64_t need = storages_[v];
            if (carried.count(v)) {
                physical[v] = uint32_t(sizes.size());
                sizes.push_back(need);
                continue;
            }
            auto it = free.lower_bound(need);
            if (it == free.end() && !free.empty()) it = std::prev(free.end());
            if (it != free.end()) {
                physical[v] = it->second;
                sizes[it->second] = std::max(sizes[it->second], need);
                free.erase(it);
            } else {
                physical[v] = uint32_t(sizes.size());
                sizes.push_back(need);
            }
        }
        for (const uint32_t v : endAt[s]) free.emplace(sizes[physical[v]], physical[v]);
    }
    // Regions laid out one after the other, 64-element aligned.
    std::vector<uint64_t> base(sizes.size());
    uint64_t total = 0;
    for (size_t r = 0; r < sizes.size(); ++r) { base[r] = total; total += (sizes[r] + 63) / 64 * 64; }
    plan_.arenaElements = std::max<uint64_t>(total, 64);
    auto place = [&](TensorView& v) {
        if (v.space != Space::Arena) return;
        v.offset += base[physical[v.storage]];
        v.storage = physical[v.storage];
    };
    for (auto& s : plan_.steps) forEachView(s, place);
    if (plan_.arenaElements > std::numeric_limits<uint32_t>::max()) { error = "activation arena exceeds 2^32 elements"; return false; }
    // Encoder reuse: every encoder step is a convolution on batch 2, and each carried
    // output is one dense [2, C, H, W] tensor.
    plan_.encoderReusable = !carried.empty();
    for (const auto& s : plan_.steps) {
        if (!s.encoder) continue;
        if ((s.op != StepOp::Conv && s.op != StepOp::Deconv) || s.out.dims[0] != 2 || !s.out.contiguous()) plan_.encoderReusable = false;
        if (s.out.space == Space::Arena && carried.count(storageOf_[&s - plan_.steps.data()])) {
            const uint64_t half = uint64_t(s.out.dims[1] * s.out.dims[2] * s.out.dims[3]);
            plan_.encoderCarry.push_back({s.out.offset + half, s.out.offset, half});
        }
    }
    if (!plan_.encoderReusable) plan_.encoderCarry.clear();
    return true;
}

bool Planner::run(uint32_t height, uint32_t width, std::string& error)
{
    if (model_.inputs.size() != 1 || model_.outputs.size() != 1) { error = "expects one input and one output"; return false; }
    const auto& in = model_.inputs[0];
    if (in.dims.size() != 4 || (in.dims[1] != 7 && in.dims[1] != -1)) { error = "expects input [N, 7, H, W] (vs-mlrt v2 layout)"; return false; }
    plan_ = Plan{};
    plan_.height = height;
    plan_.width = width;
    for (size_t i = 0; i < model_.nodes.size(); ++i) {
        for (const auto& name : model_.nodes[i].inputs)
            if (!name.empty()) consumers_[name].push_back(i);
        for (const auto& name : model_.nodes[i].outputs)
            if (!name.empty()) producers_[name] = i;
    }
    for (const auto& [name, tensor] : model_.initializers) {
        bool ok = false;
        CpuTensor t = CpuTensor::fromOnnx(tensor, error, ok);
        if (!ok) return false;
        setConst(name, std::move(t));
    }
    const int64_t inDims[4]{1, 7, int64_t(height), int64_t(width)};
    plan_.input = TensorView::dense(Space::Input, kNoStorage, 0, inDims);
    setOperand(in.name, single(plan_.input));

    for (size_t i = 0; i < model_.nodes.size(); ++i) {
        if (absorbed_.count(i)) continue;
        const OnnxNode& n = model_.nodes[i];
        bool done = false;
        if (n.op == "GridSample" || n.op == "Resize") {
            // Operand consumers (they read the parts of a Concat directly).
            const Value* xv = find(n.inputs[0]);
            if (!xv) { error = std::format("{} '{}': input not computed", n.op, n.name); return false; }
            if (!xv->isConst) {
                PlanStep s;
                s.name = n.name;
                s.source = bounded(xv->operand, n.name);
                const auto& xd = s.source.dims;
                if (n.op == "Resize") {
                    const auto mode = n.strings.count("mode") ? n.strings.at("mode") : std::string("nearest");
                    const auto ctm = n.strings.count("coordinate_transformation_mode") ? n.strings.at("coordinate_transformation_mode") : std::string("half_pixel");
                    if (mode != "linear" || (ctm != "half_pixel" && ctm != "align_corners") || n.intOr("antialias", 0) || n.intOr("exclude_outside", 0)) {
                        error = std::format("Resize '{}': {} / {} not planned", n.name, mode, ctm);
                        return false;
                    }
                    s.op = StepOp::Resize;
                    s.alignCorners = ctm == "align_corners";
                    int64_t d[4];
                    std::copy(xd, xd + 4, d);
                    const Value* sizes = n.inputs.size() > 3 && !n.inputs[3].empty() ? find(n.inputs[3]) : nullptr;
                    const Value* scales = n.inputs.size() > 2 && !n.inputs[2].empty() ? find(n.inputs[2]) : nullptr;
                    if (sizes && sizes->isConst && sizes->constant.count() == 4) {
                        for (int k = 0; k < 4; ++k) d[k] = int64_t(sizes->constant.at(size_t(k)));
                        s.scaleY = float(d[2]) / float(xd[2]);
                        s.scaleX = float(d[3]) / float(xd[3]);
                    } else if (scales && scales->isConst && scales->constant.count() == 4 && !scales->constant.isInt) {
                        const auto& f = scales->constant.f;
                        s.scaleY = f[2];
                        s.scaleX = f[3];
                        d[2] = int64_t(std::floor(float(xd[2]) * f[2]));
                        d[3] = int64_t(std::floor(float(xd[3]) * f[3]));
                        if (f[0] != 1.0f || f[1] != 1.0f) { error = "Resize: batch/channel scale"; return false; }
                    } else { error = std::format("Resize '{}': scales/sizes must be constant", n.name); return false; }
                    if (d[0] != xd[0] || d[1] != xd[1]) { error = "Resize: batch/channel resize"; return false; }
                    s.out = newDense(d);
                } else {
                    const auto mode = n.strings.count("mode") ? n.strings.at("mode") : std::string("bilinear");
                    const auto padding = n.strings.count("padding_mode") ? n.strings.at("padding_mode") : std::string("zeros");
                    if (mode != "bilinear" || (padding != "border" && padding != "zeros")) {
                        error = std::format("GridSample '{}': {} / {}", n.name, mode, padding);
                        return false;
                    }
                    s.op = StepOp::GridSample;
                    s.alignCorners = n.intOr("align_corners", 0) != 0;
                    s.border = padding == "border";
                    const Value* g = find(n.inputs[1]);
                    if (!g || g->isConst) { error = std::format("GridSample '{}': constant grid", n.name); return false; }
                    const auto& gd = g->operand.dims;
                    if (gd[3] != 2 || gd[0] != xd[0]) { error = "GridSample: grid shape"; return false; }
                    if (!matchFlowGrid(n, xd[0], gd[1], gd[2], s.alignCorners, s, error)) {
                        if (!error.empty()) return false;
                        if (!viewOf(n.inputs[1], s.in[1], error)) return false;
                    }
                    const int64_t d[4]{xd[0], xd[1], gd[1], gd[2]};
                    s.out = newDense(d);
                }
                setOperand(n.outputs[0], single(s.out));
                emit(std::move(s));
                done = true;
            }
        }
        if (!done && !planNode(i, error)) {
            if (error.find('\'') == std::string::npos) error = std::format("{} '{}': {}", n.op, n.name, error);
            return false;
        }
    }

    // Output: the producing step writes the Output space directly when it can.
    const Value* out = find(model_.outputs[0].name);
    if (!out) { error = "output not computed"; return false; }
    if (out->isConst) { error = "output does not depend on the input"; return false; }
    const auto& od = out->operand.dims;
    if (od[0] != 1 || od[1] != 3 || od[2] != height || od[3] != width) {
        error = std::format("output is [{}, {}, {}, {}], expected [1, 3, {}, {}]", od[0], od[1], od[2], od[3], height, width);
        return false;
    }
    const int64_t outDims[4]{1, 3, int64_t(height), int64_t(width)};
    plan_.output = TensorView::dense(Space::Output, kNoStorage, 0, outDims);
    bool direct = false;
    if (out->operand.parts.size() == 1 && uses(model_.outputs[0].name) == 1) {
        const TensorView& v = out->operand.parts[0];
        if (v.space == Space::Arena && v.contiguous() && v.offset == 0 && storages_[v.storage] == v.count()) {
            size_t writers = 0;
            PlanStep* writer = nullptr;
            for (auto& s : plan_.steps)
                if (s.out.space == Space::Arena && s.out.storage == v.storage) { ++writers; writer = &s; }
            if (writers == 1 && writer->out.offset == 0 && writer->out.contiguous() && writer->out.count() == v.count()) {
                writer->out = plan_.output;
                direct = true;
            }
        }
    }
    if (!direct) {
        PlanStep s;
        s.op = StepOp::Eltwise;
        s.code = EltwiseCode::Copy;
        s.name = "output";
        s.in[0] = materialize(out->operand, "output");
        s.out = plan_.output;
        emit(s);
    }
    eliminateDeadSteps();
    foldWarps();
    foldUpsamples();
    if (!allocate(error)) return false;

    plan_.summary = std::format("{}x{}: {} steps, fp16 arena {:.1f} MB, constants {:.1f} MB, {:.2f} GMAC",
        width, height, plan_.steps.size(), double(plan_.arenaElements) * 2.0 / 1048576.0,
        double(plan_.constants.size()) * 4.0 / 1048576.0, double(plan_.totalMacs) / 1e9);
    return true;
}

} // namespace

bool buildPlan(const OnnxModel& model, uint32_t height, uint32_t width, Plan& plan, std::string& error)
{
    Planner planner(model, plan);
    return planner.run(height, width, error);
}

} // namespace veyra::lnx::fg
