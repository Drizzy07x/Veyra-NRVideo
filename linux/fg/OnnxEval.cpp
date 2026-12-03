// SPDX-License-Identifier: GPL-3.0-only
#include "fg/OnnxEval.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <functional>
#include <numeric>

namespace veyra::lnx::fg {

using ::veyra::beauty::OnnxNode;

size_t CpuTensor::count() const
{
    size_t n = 1;
    for (const auto d : dims) n *= size_t(std::max<int64_t>(d, 0));
    return n;
}

CpuTensor CpuTensor::floats(std::vector<int64_t> dims, float fill)
{
    CpuTensor t;
    t.dims = std::move(dims);
    t.f.assign(t.count(), fill);
    return t;
}

CpuTensor CpuTensor::ints(std::vector<int64_t> dims, int64_t fill)
{
    CpuTensor t;
    t.dims = std::move(dims);
    t.isInt = true;
    t.i.assign(t.count(), fill);
    return t;
}

CpuTensor CpuTensor::fromOnnx(const ::veyra::beauty::OnnxTensor& tensor, std::string& error, bool& ok)
{
    CpuTensor t;
    t.dims = tensor.dims;
    ok = true;
    if (tensor.dataType == 1) {
        t.f = tensor.floats;
    } else if (tensor.dataType == 7) {
        t.isInt = true;
        t.i = tensor.ints;
    } else {
        error = std::format("tensor '{}' has data type {} (only float and int64 are read)", tensor.name, tensor.dataType);
        ok = false;
        return t;
    }
    if ((t.isInt ? t.i.size() : t.f.size()) != t.count()) {
        error = std::format("tensor '{}' holds {} values for {} elements", tensor.name,
            t.isInt ? t.i.size() : t.f.size(), t.count());
        ok = false;
    }
    return t;
}

namespace {

std::vector<int64_t> stridesOf(const std::vector<int64_t>& dims)
{
    std::vector<int64_t> s(dims.size(), 1);
    for (int k = int(dims.size()) - 2; k >= 0; --k) s[size_t(k)] = s[size_t(k) + 1] * dims[size_t(k) + 1];
    return s;
}

bool broadcastDims(const std::vector<int64_t>& a, const std::vector<int64_t>& b, std::vector<int64_t>& out)
{
    const size_t rank = std::max(a.size(), b.size());
    out.assign(rank, 1);
    for (size_t k = 0; k < rank; ++k) {
        const int64_t da = k < rank - a.size() ? 1 : a[k - (rank - a.size())];
        const int64_t db = k < rank - b.size() ? 1 : b[k - (rank - b.size())];
        if (da != db && da != 1 && db != 1) return false;
        out[k] = da == 1 ? db : da;
    }
    return true;
}

// Strides of `in` read at the rank of `out` (0 where `in` broadcasts).
std::vector<int64_t> broadcastStrides(const std::vector<int64_t>& in, const std::vector<int64_t>& out)
{
    const auto own = stridesOf(in);
    std::vector<int64_t> s(out.size(), 0);
    const size_t lead = out.size() - in.size();
    for (size_t k = 0; k < in.size(); ++k) s[lead + k] = in[k] == 1 ? 0 : own[k];
    return s;
}

// Odometer over `dims`: fn(linear output index, offset into each input).
void forEach(const std::vector<int64_t>& dims, const std::vector<std::vector<int64_t>>& strides,
    const std::function<void(size_t, const int64_t*)>& fn)
{
    size_t total = 1;
    for (const auto d : dims) total *= size_t(d);
    if (total == 0) return;
    const size_t rank = dims.size(), inputs = strides.size();
    std::vector<int64_t> index(rank, 0), offset(inputs, 0);
    for (size_t linear = 0; linear < total; ++linear) {
        fn(linear, offset.data());
        for (int k = int(rank) - 1; k >= 0; --k) {
            const size_t d = size_t(k);
            ++index[d];
            for (size_t i = 0; i < inputs; ++i) offset[i] += strides[i][d];
            if (index[d] < dims[d]) break;
            for (size_t i = 0; i < inputs; ++i) offset[i] -= strides[i][d] * index[d];
            index[d] = 0;
        }
    }
}

int64_t normAxis(int64_t axis, size_t rank) { return axis < 0 ? axis + int64_t(rank) : axis; }

std::vector<int64_t> intValues(const CpuTensor& t)
{
    if (t.isInt) return t.i;
    std::vector<int64_t> v(t.f.size());
    for (size_t k = 0; k < v.size(); ++k) v[k] = int64_t(t.f[k]);
    return v;
}

std::vector<float> floatValues(const CpuTensor& t)
{
    if (!t.isInt) return t.f;
    std::vector<float> v(t.i.size());
    for (size_t k = 0; k < v.size(); ++k) v[k] = float(t.i[k]);
    return v;
}

// Copies element `from` of `src` to element `to` of `dst` (same type).
inline void copyElement(const CpuTensor& src, size_t from, CpuTensor& dst, size_t to)
{
    if (src.isInt) dst.i[to] = src.i[from];
    else dst.f[to] = src.f[from];
}

CpuTensor like(const CpuTensor& src, std::vector<int64_t> dims)
{
    return src.isInt ? CpuTensor::ints(std::move(dims)) : CpuTensor::floats(std::move(dims));
}

bool binary(const OnnxNode& node, const CpuTensor& a, const CpuTensor& b, CpuTensor& out, std::string& error)
{
    const std::string& op = node.op;
    std::vector<int64_t> dims;
    if (!broadcastDims(a.dims, b.dims, dims)) { error = op + ": shapes do not broadcast"; return false; }
    const auto sa = broadcastStrides(a.dims, dims), sb = broadcastStrides(b.dims, dims);
    if (op == "Equal") {
        out = CpuTensor::ints(dims);
        forEach(dims, {sa, sb}, [&](size_t o, const int64_t* off) {
            out.i[o] = a.at(size_t(off[0])) == b.at(size_t(off[1])) ? 1 : 0;
        });
        return true;
    }
    if (a.isInt != b.isInt) { error = op + ": mixed int64 and float inputs"; return false; }
    if (a.isInt) {
        out = CpuTensor::ints(dims);
        const bool fmod = node.intOr("fmod", 0) != 0;
        bool ok = true;
        forEach(dims, {sa, sb}, [&](size_t o, const int64_t* off) {
            const int64_t x = a.i[size_t(off[0])], y = b.i[size_t(off[1])];
            int64_t r = 0;
            if (op == "Add") r = x + y;
            else if (op == "Sub") r = x - y;
            else if (op == "Mul") r = x * y;
            else if (op == "Div" || op == "Mod") {
                if (y == 0) { ok = false; return; }
                if (op == "Div") r = x / y;
                else {
                    r = x % y;
                    if (!fmod && r != 0 && ((r < 0) != (y < 0))) r += y;
                }
            }
            out.i[o] = r;
        });
        if (!ok) { error = op + ": integer division by zero"; return false; }
        return true;
    }
    out = CpuTensor::floats(dims);
    forEach(dims, {sa, sb}, [&](size_t o, const int64_t* off) {
        const float x = a.f[size_t(off[0])], y = b.f[size_t(off[1])];
        float r = 0;
        if (op == "Add") r = x + y;
        else if (op == "Sub") r = x - y;
        else if (op == "Mul") r = x * y;
        else if (op == "Div") r = x / y;
        else if (op == "Mod") r = std::fmod(x, y);
        out.f[o] = r;
    });
    return true;
}

bool conv(const OnnxNode& node, const CpuTensor& x, const CpuTensor& w, const CpuTensor* b, CpuTensor& out, std::string& error)
{
    if (x.dims.size() != 4 || w.dims.size() != 4 || x.isInt || w.isInt) { error = "Conv: 4-D float tensors only"; return false; }
    if (node.strings.count("auto_pad") && node.strings.at("auto_pad") != "NOTSET") { error = "Conv: auto_pad"; return false; }
    const int64_t group = node.intOr("group", 1);
    const auto pads = node.ints.count("pads") ? node.ints.at("pads") : std::vector<int64_t>{0, 0, 0, 0};
    const auto strides = node.ints.count("strides") ? node.ints.at("strides") : std::vector<int64_t>{1, 1};
    const auto dil = node.ints.count("dilations") ? node.ints.at("dilations") : std::vector<int64_t>{1, 1};
    const int64_t n = x.dims[0], c = x.dims[1], h = x.dims[2], wd = x.dims[3];
    const int64_t m = w.dims[0], cg = w.dims[1], kh = w.dims[2], kw = w.dims[3];
    if (cg * group != c || m % group) { error = "Conv: channel / group mismatch"; return false; }
    const int64_t oh = (h + pads[0] + pads[2] - dil[0] * (kh - 1) - 1) / strides[0] + 1;
    const int64_t ow = (wd + pads[1] + pads[3] - dil[1] * (kw - 1) - 1) / strides[1] + 1;
    out = CpuTensor::floats({n, m, oh, ow});
    const int64_t mg = m / group;
    for (int64_t in = 0; in < n; ++in)
        for (int64_t om = 0; om < m; ++om) {
            const int64_t g = om / mg;
            const float bias = b ? b->f[size_t(om)] : 0.0f;
            for (int64_t y = 0; y < oh; ++y)
                for (int64_t xo = 0; xo < ow; ++xo) {
                    double acc = bias;
                    for (int64_t ic = 0; ic < cg; ++ic) {
                        const int64_t ch = g * cg + ic;
                        for (int64_t ky = 0; ky < kh; ++ky) {
                            const int64_t iy = y * strides[0] - pads[0] + ky * dil[0];
                            if (iy < 0 || iy >= h) continue;
                            for (int64_t kx = 0; kx < kw; ++kx) {
                                const int64_t ix = xo * strides[1] - pads[1] + kx * dil[1];
                                if (ix < 0 || ix >= wd) continue;
                                acc += double(x.f[size_t(((in * c + ch) * h + iy) * wd + ix)]) *
                                       w.f[size_t(((om * cg + ic) * kh + ky) * kw + kx)];
                            }
                        }
                    }
                    out.f[size_t(((in * m + om) * oh + y) * ow + xo)] = float(acc);
                }
        }
    return true;
}

bool convTranspose(const OnnxNode& node, const CpuTensor& x, const CpuTensor& w, const CpuTensor* b, CpuTensor& out, std::string& error)
{
    if (x.dims.size() != 4 || w.dims.size() != 4 || x.isInt || w.isInt) { error = "ConvTranspose: 4-D float tensors only"; return false; }
    if (node.intOr("group", 1) != 1) { error = "ConvTranspose: group != 1"; return false; }
    if (node.ints.count("output_shape")) { error = "ConvTranspose: output_shape"; return false; }
    const auto pads = node.ints.count("pads") ? node.ints.at("pads") : std::vector<int64_t>{0, 0, 0, 0};
    const auto strides = node.ints.count("strides") ? node.ints.at("strides") : std::vector<int64_t>{1, 1};
    const auto dil = node.ints.count("dilations") ? node.ints.at("dilations") : std::vector<int64_t>{1, 1};
    const auto opad = node.ints.count("output_padding") ? node.ints.at("output_padding") : std::vector<int64_t>{0, 0};
    const int64_t n = x.dims[0], c = x.dims[1], h = x.dims[2], wd = x.dims[3];
    const int64_t m = w.dims[1], kh = w.dims[2], kw = w.dims[3];
    if (w.dims[0] != c) { error = "ConvTranspose: channel mismatch"; return false; }
    const int64_t oh = strides[0] * (h - 1) + opad[0] + (kh - 1) * dil[0] + 1 - pads[0] - pads[2];
    const int64_t ow = strides[1] * (wd - 1) + opad[1] + (kw - 1) * dil[1] + 1 - pads[1] - pads[3];
    out = CpuTensor::floats({n, m, oh, ow});
    std::vector<double> acc(size_t(oh * ow));
    for (int64_t in = 0; in < n; ++in)
        for (int64_t om = 0; om < m; ++om) {
            std::fill(acc.begin(), acc.end(), b ? double(b->f[size_t(om)]) : 0.0);
            for (int64_t ic = 0; ic < c; ++ic)
                for (int64_t iy = 0; iy < h; ++iy)
                    for (int64_t ix = 0; ix < wd; ++ix) {
                        const double v = x.f[size_t(((in * c + ic) * h + iy) * wd + ix)];
                        for (int64_t ky = 0; ky < kh; ++ky) {
                            const int64_t y = iy * strides[0] - pads[0] + ky * dil[0];
                            if (y < 0 || y >= oh) continue;
                            for (int64_t kx = 0; kx < kw; ++kx) {
                                const int64_t xo = ix * strides[1] - pads[1] + kx * dil[1];
                                if (xo < 0 || xo >= ow) continue;
                                acc[size_t(y * ow + xo)] += v * w.f[size_t(((ic * m + om) * kh + ky) * kw + kx)];
                            }
                        }
                    }
            for (size_t k = 0; k < acc.size(); ++k) out.f[size_t((in * m + om) * oh * ow) + k] = float(acc[k]);
        }
    return true;
}

bool resize(const OnnxNode& node, const std::vector<const CpuTensor*>& in, CpuTensor& out, std::string& error)
{
    const CpuTensor& x = *in[0];
    const auto mode = node.strings.count("mode") ? node.strings.at("mode") : std::string("nearest");
    const auto ctm = node.strings.count("coordinate_transformation_mode") ? node.strings.at("coordinate_transformation_mode") : std::string("half_pixel");
    if (mode != "linear" || (ctm != "half_pixel" && ctm != "align_corners") || x.dims.size() != 4 || x.isInt) {
        error = std::format("Resize: mode {} / {} not supported", mode, ctm);
        return false;
    }
    if (node.intOr("antialias", 0) || node.intOr("exclude_outside", 0)) { error = "Resize: antialias / exclude_outside"; return false; }
    std::vector<float> scales;
    std::vector<int64_t> dims = x.dims;
    if (in.size() > 3 && in[3] && in[3]->count()) {
        const auto sizes = intValues(*in[3]);
        if (sizes.size() != 4) { error = "Resize: sizes rank"; return false; }
        dims = sizes;
        for (size_t k = 0; k < 4; ++k) scales.push_back(float(dims[k]) / float(x.dims[k]));
    } else if (in.size() > 2 && in[2] && in[2]->count()) {
        scales = floatValues(*in[2]);
        if (scales.size() != 4) { error = "Resize: scales rank"; return false; }
        for (size_t k = 0; k < 4; ++k) dims[k] = int64_t(std::floor(float(x.dims[k]) * scales[k]));
    } else { error = "Resize: neither scales nor sizes"; return false; }
    if (dims[0] != x.dims[0] || dims[1] != x.dims[1]) { error = "Resize: batch/channel resize"; return false; }
    out = CpuTensor::floats(dims);
    const int64_t ih = x.dims[2], iw = x.dims[3], oh = dims[2], ow = dims[3];
    auto source = [&](int64_t o, float scale, int64_t inLen, int64_t outLen) {
        float s = ctm == "half_pixel" ? (float(o) + 0.5f) / scale - 0.5f
                                      : (outLen > 1 ? float(o) * float(inLen - 1) / float(outLen - 1) : 0.0f);
        return std::clamp(s, 0.0f, float(inLen - 1));
    };
    for (int64_t p = 0; p < dims[0] * dims[1]; ++p)
        for (int64_t y = 0; y < oh; ++y) {
            const float sy = source(y, scales[2], ih, oh);
            const int64_t y0 = int64_t(sy), y1 = std::min(y0 + 1, ih - 1);
            const float fy = sy - float(y0);
            for (int64_t xo = 0; xo < ow; ++xo) {
                const float sx = source(xo, scales[3], iw, ow);
                const int64_t x0 = int64_t(sx), x1 = std::min(x0 + 1, iw - 1);
                const float fx = sx - float(x0);
                const float* plane = x.f.data() + p * ih * iw;
                const float top = plane[y0 * iw + x0] * (1 - fx) + plane[y0 * iw + x1] * fx;
                const float bot = plane[y1 * iw + x0] * (1 - fx) + plane[y1 * iw + x1] * fx;
                out.f[size_t((p * oh + y) * ow + xo)] = top * (1 - fy) + bot * fy;
            }
        }
    return true;
}

bool gridSample(const OnnxNode& node, const CpuTensor& x, const CpuTensor& grid, CpuTensor& out, std::string& error)
{
    const auto mode = node.strings.count("mode") ? node.strings.at("mode") : std::string("bilinear");
    const auto padding = node.strings.count("padding_mode") ? node.strings.at("padding_mode") : std::string("zeros");
    const bool align = node.intOr("align_corners", 0) != 0;
    if (mode != "bilinear" || (padding != "border" && padding != "zeros") || x.dims.size() != 4 || grid.dims.size() != 4 ||
        grid.dims[3] != 2 || grid.dims[0] != x.dims[0]) {
        error = std::format("GridSample: {} / {} not supported", mode, padding);
        return false;
    }
    const int64_t n = x.dims[0], c = x.dims[1], h = x.dims[2], w = x.dims[3], oh = grid.dims[1], ow = grid.dims[2];
    out = CpuTensor::floats({n, c, oh, ow});
    auto unnorm = [&](float g, int64_t len) {
        return align ? (g + 1.0f) * 0.5f * float(len - 1) : ((g + 1.0f) * float(len) - 1.0f) * 0.5f;
    };
    for (int64_t in = 0; in < n; ++in)
        for (int64_t y = 0; y < oh; ++y)
            for (int64_t xo = 0; xo < ow; ++xo) {
                const size_t gi = size_t(((in * oh + y) * ow + xo) * 2);
                float sx = unnorm(grid.f[gi], w), sy = unnorm(grid.f[gi + 1], h);
                if (padding == "border") {
                    sx = std::clamp(sx, 0.0f, float(w - 1));
                    sy = std::clamp(sy, 0.0f, float(h - 1));
                }
                const int64_t x0 = int64_t(std::floor(sx)), y0 = int64_t(std::floor(sy));
                const float fx = sx - float(x0), fy = sy - float(y0);
                for (int64_t ch = 0; ch < c; ++ch) {
                    const float* plane = x.f.data() + (in * c + ch) * h * w;
                    auto tap = [&](int64_t yy, int64_t xx) {
                        return (yy < 0 || yy >= h || xx < 0 || xx >= w) ? 0.0f : plane[yy * w + xx];
                    };
                    const float v = tap(y0, x0) * (1 - fx) * (1 - fy) + tap(y0, x0 + 1) * fx * (1 - fy) +
                                    tap(y0 + 1, x0) * (1 - fx) * fy + tap(y0 + 1, x0 + 1) * fx * fy;
                    out.f[size_t(((in * c + ch) * oh + y) * ow + xo)] = v;
                }
            }
    return true;
}

bool pad(const OnnxNode& node, const std::vector<const CpuTensor*>& in, CpuTensor& out, std::string& error)
{
    const CpuTensor& x = *in[0];
    const auto pads = intValues(*in[1]);
    const size_t rank = x.dims.size();
    if (pads.size() != rank * 2) { error = "Pad: pads size"; return false; }
    const auto mode = node.strings.count("mode") ? node.strings.at("mode") : std::string("constant");
    const double value = in.size() > 2 && in[2] && in[2]->count() ? in[2]->at(0) : 0.0;
    std::vector<int64_t> dims(rank);
    for (size_t k = 0; k < rank; ++k) {
        dims[k] = x.dims[k] + pads[k] + pads[k + rank];
        if (dims[k] < 0) { error = "Pad: negative size"; return false; }
        if (mode == "reflect" && (pads[k] >= x.dims[k] || pads[k + rank] >= x.dims[k]) && (pads[k] > 0 || pads[k + rank] > 0)) {
            error = "Pad: reflect wider than the tensor"; return false;
        }
    }
    if (mode != "constant" && mode != "reflect" && mode != "edge") { error = "Pad: mode " + mode; return false; }
    out = like(x, dims);
    const auto srcStrides = stridesOf(x.dims);
    std::vector<int64_t> index(rank, 0);
    const size_t total = out.count();
    for (size_t o = 0; o < total; ++o) {
        size_t rem = o;
        int64_t src = 0;
        bool inside = true;
        for (int k = int(rank) - 1; k >= 0; --k) {
            const size_t d = size_t(k);
            const int64_t pos = int64_t(rem % size_t(dims[d])) - pads[d];
            rem /= size_t(dims[d]);
            int64_t s = pos;
            if (pos < 0 || pos >= x.dims[d]) {
                if (mode == "constant") { inside = false; break; }
                if (mode == "edge") s = std::clamp<int64_t>(pos, 0, x.dims[d] - 1);
                else s = pos < 0 ? -pos : 2 * (x.dims[d] - 1) - pos;
            }
            src += s * srcStrides[d];
        }
        if (inside) copyElement(x, size_t(src), out, o);
        else if (out.isInt) out.i[o] = int64_t(value);
        else out.f[o] = float(value);
    }
    return true;
}

} // namespace

bool evalNode(const OnnxNode& node, const std::vector<const CpuTensor*>& in, std::vector<CpuTensor>& outs, std::string& error)
{
    const std::string& op = node.op;
    auto need = [&](size_t n) {
        if (in.size() < n) { error = std::format("{} '{}': expects {} inputs", op, node.name, n); return false; }
        for (size_t k = 0; k < n; ++k)
            if (!in[k]) { error = std::format("{} '{}': input {} missing", op, node.name, k); return false; }
        return true;
    };
    outs.assign(std::max<size_t>(node.outputs.size(), 1), CpuTensor{});
    CpuTensor& out = outs[0];

    if (op == "Constant") {
        const auto it = node.tensors.find("value");
        if (it != node.tensors.end()) {
            bool ok = false;
            out = CpuTensor::fromOnnx(it->second, error, ok);
            return ok;
        }
        if (node.floats.count("value_float")) { out = CpuTensor::floats({}, node.floats.at("value_float").front()); return true; }
        if (node.ints.count("value_int")) { out = CpuTensor::ints({}, node.ints.at("value_int").front()); return true; }
        error = "Constant without a value"; return false;
    }
    if (op == "Identity") { if (!need(1)) return false; out = *in[0]; return true; }
    if (op == "Shape") {
        if (!need(1)) return false;
        const int64_t rank = int64_t(in[0]->dims.size());
        int64_t start = normAxis(node.intOr("start", 0), size_t(rank)), end = node.ints.count("end") ? normAxis(node.intOr("end", rank), size_t(rank)) : rank;
        start = std::clamp<int64_t>(start, 0, rank); end = std::clamp<int64_t>(end, start, rank);
        out = CpuTensor::ints({end - start});
        for (int64_t k = start; k < end; ++k) out.i[size_t(k - start)] = in[0]->dims[size_t(k)];
        return true;
    }
    if (op == "Cast") {
        if (!need(1)) return false;
        const int64_t to = node.intOr("to", 0);
        if (to == 1) { out = CpuTensor::floats(in[0]->dims); out.f = floatValues(*in[0]); return true; }
        if (to == 7) { out = CpuTensor::ints(in[0]->dims); out.i = intValues(*in[0]); return true; }
        error = std::format("Cast to {}", to); return false;
    }
    if (op == "Range") {
        if (!need(3)) return false;
        const bool isInt = in[0]->isInt;
        const double start = in[0]->at(0), limit = in[1]->at(0), delta = in[2]->at(0);
        if (delta == 0) { error = "Range: delta 0"; return false; }
        const int64_t n = std::max<int64_t>(int64_t(std::ceil((limit - start) / delta)), 0);
        out = isInt ? CpuTensor::ints({n}) : CpuTensor::floats({n});
        for (int64_t k = 0; k < n; ++k) {
            if (isInt) out.i[size_t(k)] = int64_t(start) + k * int64_t(delta);
            else out.f[size_t(k)] = float(start + double(k) * delta);
        }
        return true;
    }
    if (op == "ConstantOfShape") {
        if (!need(1)) return false;
        const auto dims = intValues(*in[0]);
        const auto it = node.tensors.find("value");
        if (it == node.tensors.end()) { out = CpuTensor::floats(dims); return true; }
        bool ok = false;
        const CpuTensor v = CpuTensor::fromOnnx(it->second, error, ok);
        if (!ok || v.count() != 1) { if (ok) error = "ConstantOfShape: value must hold one element"; return false; }
        out = v.isInt ? CpuTensor::ints(dims, v.i[0]) : CpuTensor::floats(dims, v.f[0]);
        return true;
    }
    if (op == "Unsqueeze" || op == "Squeeze") {
        if (!need(1)) return false;
        std::vector<int64_t> axes;
        if (in.size() > 1 && in[1]) axes = intValues(*in[1]);
        else if (node.ints.count("axes")) axes = node.ints.at("axes");
        std::vector<int64_t> dims = in[0]->dims;
        if (op == "Unsqueeze") {
            const size_t rank = dims.size() + axes.size();
            for (auto& a : axes) a = normAxis(a, rank);
            std::sort(axes.begin(), axes.end());
            for (const auto a : axes) dims.insert(dims.begin() + a, 1);
        } else {
            for (auto& a : axes) a = normAxis(a, dims.size());
            std::sort(axes.rbegin(), axes.rend());
            if (axes.empty()) dims.erase(std::remove(dims.begin(), dims.end(), 1), dims.end());
            for (const auto a : axes) dims.erase(dims.begin() + a);
        }
        out = *in[0];
        out.dims = dims;
        return true;
    }
    if (op == "Reshape") {
        if (!need(2)) return false;
        auto shape = intValues(*in[1]);
        const bool allowZero = node.intOr("allowzero", 0) != 0;
        int64_t known = 1, infer = -1;
        for (size_t k = 0; k < shape.size(); ++k) {
            if (shape[k] == 0 && !allowZero) shape[k] = k < in[0]->dims.size() ? in[0]->dims[k] : 0;
            if (shape[k] == -1) infer = int64_t(k);
            else known *= shape[k];
        }
        if (infer >= 0) shape[size_t(infer)] = known ? int64_t(in[0]->count()) / known : 0;
        out = *in[0];
        out.dims = shape;
        if (out.count() != in[0]->count()) { error = std::format("Reshape '{}': element count changes", node.name); return false; }
        return true;
    }
    if (op == "Concat") {
        if (in.empty()) { error = "Concat: no inputs"; return false; }
        for (const auto* t : in) if (!t) { error = "Concat: missing input"; return false; }
        const size_t rank = in[0]->dims.size();
        const int64_t axis = normAxis(node.intOr("axis", 0), rank);
        std::vector<int64_t> dims = in[0]->dims;
        dims[size_t(axis)] = 0;
        for (const auto* t : in) {
            if (t->dims.size() != rank || t->isInt != in[0]->isInt) { error = "Concat: rank/type mismatch"; return false; }
            dims[size_t(axis)] += t->dims[size_t(axis)];
        }
        out = like(*in[0], dims);
        int64_t outer = 1, inner = 1;
        for (int64_t k = 0; k < axis; ++k) outer *= dims[size_t(k)];
        for (size_t k = size_t(axis) + 1; k < rank; ++k) inner *= dims[k];
        size_t o = 0;
        for (int64_t p = 0; p < outer; ++p)
            for (const auto* t : in) {
                const size_t block = size_t(t->dims[size_t(axis)] * inner);
                for (size_t k = 0; k < block; ++k) copyElement(*t, size_t(p) * block + k, out, o++);
            }
        return true;
    }
    if (op == "Split") {
        if (!need(1)) return false;
        const CpuTensor& x = *in[0];
        const int64_t axis = normAxis(node.intOr("axis", 0), x.dims.size());
        std::vector<int64_t> parts;
        if (in.size() > 1 && in[1]) parts = intValues(*in[1]);
        else if (node.ints.count("split")) parts = node.ints.at("split");
        else parts.assign(node.outputs.size(), x.dims[size_t(axis)] / int64_t(node.outputs.size()));
        if (parts.size() != node.outputs.size()) { error = "Split: part count"; return false; }
        int64_t outer = 1, inner = 1;
        for (int64_t k = 0; k < axis; ++k) outer *= x.dims[size_t(k)];
        for (size_t k = size_t(axis) + 1; k < x.dims.size(); ++k) inner *= x.dims[k];
        int64_t start = 0;
        for (size_t s = 0; s < parts.size(); ++s) {
            auto dims = x.dims;
            dims[size_t(axis)] = parts[s];
            outs[s] = like(x, dims);
            size_t o = 0;
            for (int64_t p = 0; p < outer; ++p)
                for (int64_t k = 0; k < parts[s] * inner; ++k)
                    copyElement(x, size_t((p * x.dims[size_t(axis)] + start) * inner + k), outs[s], o++);
            start += parts[s];
        }
        return true;
    }
    if (op == "Gather") {
        if (!need(2)) return false;
        const CpuTensor& x = *in[0];
        const auto idx = intValues(*in[1]);
        const int64_t axis = normAxis(node.intOr("axis", 0), x.dims.size());
        std::vector<int64_t> dims(x.dims.begin(), x.dims.begin() + axis);
        dims.insert(dims.end(), in[1]->dims.begin(), in[1]->dims.end());
        dims.insert(dims.end(), x.dims.begin() + axis + 1, x.dims.end());
        out = like(x, dims);
        int64_t outer = 1, inner = 1;
        for (int64_t k = 0; k < axis; ++k) outer *= x.dims[size_t(k)];
        for (size_t k = size_t(axis) + 1; k < x.dims.size(); ++k) inner *= x.dims[k];
        const int64_t len = x.dims[size_t(axis)];
        size_t o = 0;
        for (int64_t p = 0; p < outer; ++p)
            for (const int64_t raw : idx) {
                const int64_t j = raw < 0 ? raw + len : raw;
                if (j < 0 || j >= len) { error = "Gather: index out of range"; return false; }
                for (int64_t k = 0; k < inner; ++k) copyElement(x, size_t((p * len + j) * inner + k), out, o++);
            }
        return true;
    }
    if (op == "Slice") {
        if (!need(3)) return false;
        const CpuTensor& x = *in[0];
        const size_t rank = x.dims.size();
        const auto starts = intValues(*in[1]), ends = intValues(*in[2]);
        std::vector<int64_t> axes, steps;
        if (in.size() > 3 && in[3]) axes = intValues(*in[3]);
        else { axes.resize(starts.size()); std::iota(axes.begin(), axes.end(), 0); }
        if (in.size() > 4 && in[4]) steps = intValues(*in[4]);
        else steps.assign(starts.size(), 1);
        std::vector<int64_t> begin(rank, 0), step(rank, 1), dims = x.dims;
        for (size_t k = 0; k < starts.size(); ++k) {
            const size_t a = size_t(normAxis(axes[k], rank));
            const int64_t len = x.dims[a], st = steps[k];
            if (st == 0) { error = "Slice: step 0"; return false; }
            int64_t s = starts[k] < 0 ? starts[k] + len : starts[k];
            int64_t e = ends[k] < 0 ? ends[k] + len : ends[k];
            if (st > 0) { s = std::clamp<int64_t>(s, 0, len); e = std::clamp<int64_t>(e, 0, len); dims[a] = std::max<int64_t>(0, (e - s + st - 1) / st); }
            else { s = std::clamp<int64_t>(s, 0, len - 1); e = std::clamp<int64_t>(e, -1, len - 1); dims[a] = std::max<int64_t>(0, (s - e - st - 1) / -st); }
            begin[a] = s; step[a] = st;
        }
        out = like(x, dims);
        const auto xs = stridesOf(x.dims);
        std::vector<int64_t> srcStrides(rank);
        int64_t base = 0;
        for (size_t k = 0; k < rank; ++k) { srcStrides[k] = xs[k] * step[k]; base += begin[k] * xs[k]; }
        forEach(dims, {srcStrides}, [&](size_t o, const int64_t* off) { copyElement(x, size_t(base + off[0]), out, o); });
        return true;
    }
    if (op == "Transpose") {
        if (!need(1)) return false;
        const CpuTensor& x = *in[0];
        const size_t rank = x.dims.size();
        std::vector<int64_t> perm = node.ints.count("perm") ? node.ints.at("perm") : std::vector<int64_t>{};
        if (perm.empty()) { perm.resize(rank); for (size_t k = 0; k < rank; ++k) perm[k] = int64_t(rank - 1 - k); }
        const auto xs = stridesOf(x.dims);
        std::vector<int64_t> dims(rank), s(rank);
        for (size_t k = 0; k < rank; ++k) { dims[k] = x.dims[size_t(perm[k])]; s[k] = xs[size_t(perm[k])]; }
        out = like(x, dims);
        forEach(dims, {s}, [&](size_t o, const int64_t* off) { copyElement(x, size_t(off[0]), out, o); });
        return true;
    }
    if (op == "Expand") {
        if (!need(2)) return false;
        std::vector<int64_t> dims;
        if (!broadcastDims(in[0]->dims, intValues(*in[1]), dims)) { error = "Expand: shapes do not broadcast"; return false; }
        out = like(*in[0], dims);
        forEach(dims, {broadcastStrides(in[0]->dims, dims)}, [&](size_t o, const int64_t* off) { copyElement(*in[0], size_t(off[0]), out, o); });
        return true;
    }
    if (op == "Where") {
        if (!need(3)) return false;
        std::vector<int64_t> d1, dims;
        if (!broadcastDims(in[0]->dims, in[1]->dims, d1) || !broadcastDims(d1, in[2]->dims, dims)) { error = "Where: broadcast"; return false; }
        if (in[1]->isInt != in[2]->isInt) { error = "Where: mixed types"; return false; }
        out = like(*in[1], dims);
        forEach(dims, {broadcastStrides(in[0]->dims, dims), broadcastStrides(in[1]->dims, dims), broadcastStrides(in[2]->dims, dims)},
            [&](size_t o, const int64_t* off) {
                if (in[0]->at(size_t(off[0])) != 0) copyElement(*in[1], size_t(off[1]), out, o);
                else copyElement(*in[2], size_t(off[2]), out, o);
            });
        return true;
    }
    if (op == "ScatterND") {
        if (!need(3)) return false;
        if (node.strings.count("reduction") && node.strings.at("reduction") != "none") { error = "ScatterND: reduction"; return false; }
        const CpuTensor& data = *in[0];
        const auto idx = intValues(*in[1]);
        const auto& idims = in[1]->dims;
        const size_t k = size_t(idims.back());
        out = data;
        const auto ds = stridesOf(data.dims);
        size_t slice = 1;
        for (size_t d = k; d < data.dims.size(); ++d) slice *= size_t(data.dims[d]);
        const size_t updates = idx.size() / k;
        if (in[2]->count() != updates * slice || in[2]->isInt != data.isInt) { error = "ScatterND: updates shape"; return false; }
        for (size_t u = 0; u < updates; ++u) {
            int64_t base = 0;
            for (size_t d = 0; d < k; ++d) {
                int64_t j = idx[u * k + d];
                if (j < 0) j += data.dims[d];
                if (j < 0 || j >= data.dims[d]) { error = "ScatterND: index out of range"; return false; }
                base += j * ds[d];
            }
            for (size_t e = 0; e < slice; ++e) copyElement(*in[2], u * slice + e, out, size_t(base) + e);
        }
        return true;
    }
    if (op == "Add" || op == "Sub" || op == "Mul" || op == "Div" || op == "Mod" || op == "Equal") {
        if (!need(2)) return false;
        return binary(node, *in[0], *in[1], out, error);
    }
    if (op == "Neg" || op == "Reciprocal" || op == "Sigmoid" || op == "LeakyRelu" || op == "Relu") {
        if (!need(1)) return false;
        out = *in[0];
        if (op == "Neg") {
            if (out.isInt) for (auto& v : out.i) v = -v;
            else for (auto& v : out.f) v = -v;
            return true;
        }
        if (out.isInt) { error = op + " on int64"; return false; }
        const float alpha = node.floats.count("alpha") ? node.floats.at("alpha").front() : 0.01f;
        for (auto& v : out.f) {
            if (op == "Reciprocal") v = 1.0f / v;
            else if (op == "Sigmoid") v = 1.0f / (1.0f + std::exp(-v));
            else if (op == "LeakyRelu") v = v >= 0 ? v : v * alpha;
            else v = std::max(v, 0.0f);
        }
        return true;
    }
    if (op == "Conv") {
        if (!need(2)) return false;
        return conv(node, *in[0], *in[1], in.size() > 2 ? in[2] : nullptr, out, error);
    }
    if (op == "ConvTranspose") {
        if (!need(2)) return false;
        return convTranspose(node, *in[0], *in[1], in.size() > 2 ? in[2] : nullptr, out, error);
    }
    if (op == "DepthToSpace") {
        if (!need(1)) return false;
        const CpuTensor& x = *in[0];
        const int64_t b = node.intOr("blocksize", 0);
        const bool crd = node.strings.count("mode") && node.strings.at("mode") == "CRD";
        if (x.dims.size() != 4 || b < 1 || x.dims[1] % (b * b)) { error = "DepthToSpace: shape"; return false; }
        const int64_t n = x.dims[0], c = x.dims[1] / (b * b), h = x.dims[2], w = x.dims[3];
        out = like(x, {n, c, h * b, w * b});
        for (int64_t in0 = 0; in0 < n; ++in0)
            for (int64_t ch = 0; ch < c; ++ch)
                for (int64_t y = 0; y < h * b; ++y)
                    for (int64_t xo = 0; xo < w * b; ++xo) {
                        const int64_t i = y % b, j = xo % b;
                        const int64_t src = crd ? ch * b * b + i * b + j : (i * b + j) * c + ch;
                        copyElement(x, size_t(((in0 * x.dims[1] + src) * h + y / b) * w + xo / b), out,
                            size_t(((in0 * c + ch) * h * b + y) * w * b + xo));
                    }
        return true;
    }
    if (op == "Resize") { if (!need(1)) return false; return resize(node, in, out, error); }
    if (op == "GridSample") { if (!need(2)) return false; return gridSample(node, *in[0], *in[1], out, error); }
    if (op == "Pad") { if (!need(2)) return false; return pad(node, in, out, error); }
    error = std::format("op {} ('{}') is not supported", op, node.name);
    return false;
}

bool evalGraph(const ::veyra::beauty::OnnxModel& model, const std::unordered_map<std::string, CpuTensor>& feeds,
    std::unordered_map<std::string, CpuTensor>& values, std::string& error)
{
    values = feeds;
    for (const auto& [name, tensor] : model.initializers) {
        if (values.count(name)) continue;
        bool ok = false;
        values[name] = CpuTensor::fromOnnx(tensor, error, ok);
        if (!ok) return false;
    }
    std::vector<const CpuTensor*> inputs;
    std::vector<CpuTensor> outputs;
    for (const auto& node : model.nodes) {
        inputs.clear();
        for (const auto& name : node.inputs) {
            if (name.empty()) { inputs.push_back(nullptr); continue; }
            const auto it = values.find(name);
            if (it == values.end()) { error = std::format("{} '{}': input '{}' not computed", node.op, node.name, name); return false; }
            inputs.push_back(&it->second);
        }
        if (!evalNode(node, inputs, outputs, error)) {
            error = std::format("{} '{}': {}", node.op, node.name, error);
            return false;
        }
        for (size_t k = 0; k < node.outputs.size(); ++k)
            if (!node.outputs[k].empty()) values[node.outputs[k]] = std::move(outputs[k]);
    }
    return true;
}

} // namespace veyra::lnx::fg
