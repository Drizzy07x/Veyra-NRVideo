// SPDX-License-Identifier: GPL-3.0-only
// veyra_fg_eval <model.onnx> <input.f32> <output.f32> <height> <width>
// Runs a RIFE ONNX export on the CPU reference evaluator. input.f32 holds the
// model input [1, 7, height, width] as raw little-endian float; output.f32
// receives the [1, 3, height, width] result. Used to check OnnxEval against
// ONNX Runtime (tools/rife_models/check_cpu_eval.py).
#include "fg/OnnxEval.h"
#include "fg/RifeScale.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>

int main(int argc, char** argv)
{
    using namespace veyra;
    if (argc != 6 && argc != 7) {
        std::fprintf(stderr, "usage: %s model.onnx input.f32 output.f32 height width [scale]\n", argv[0]);
        return 64;
    }
    const int64_t h = std::atoll(argv[4]), w = std::atoll(argv[5]);
    std::vector<uint8_t> bytes;
    std::string error;
    ::veyra::beauty::OnnxModel model;
    if (!::veyra::beauty::readFileBytes(argv[1], bytes, error) || !::veyra::beauty::parseOnnx(bytes, model, error)) {
        std::fprintf(stderr, "model: %s\n", error.c_str());
        return 1;
    }
    if (model.inputs.empty() || model.outputs.empty()) { std::fprintf(stderr, "model has no input/output\n"); return 1; }
    if (argc == 7 && !lnx::fg::applyRifeScale(model, float(std::atof(argv[6])), error)) {
        std::fprintf(stderr, "scale: %s\n", error.c_str());
        return 1;
    }
    lnx::fg::CpuTensor input = lnx::fg::CpuTensor::floats({1, 7, h, w});
    std::ifstream in(argv[2], std::ios::binary);
    if (!in.read(reinterpret_cast<char*>(input.f.data()), std::streamsize(input.f.size() * 4))) {
        std::fprintf(stderr, "input: cannot read %zu floats\n", input.f.size());
        return 1;
    }
    std::unordered_map<std::string, lnx::fg::CpuTensor> feeds{{model.inputs[0].name, std::move(input)}}, values;
    const auto start = std::chrono::steady_clock::now();
    if (!lnx::fg::evalGraph(model, feeds, values, error)) { std::fprintf(stderr, "eval: %s\n", error.c_str()); return 1; }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    const auto& out = values.at(model.outputs[0].name);
    std::fprintf(stderr, "output [%lld, %lld, %lld, %lld] in %.0f ms\n", (long long)out.dims[0], (long long)out.dims[1],
        (long long)out.dims[2], (long long)out.dims[3], ms);
    std::ofstream o(argv[3], std::ios::binary);
    o.write(reinterpret_cast<const char*>(out.f.data()), std::streamsize(out.f.size() * 4));
    return o ? 0 : 1;
}
