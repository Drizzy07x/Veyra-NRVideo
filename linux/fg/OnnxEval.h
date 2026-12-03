#pragma once

// CPU evaluation of the ONNX op set used by the Practical-RIFE exports
// (vs-mlrt "v2" layout). Two uses: the frame-generation planner folds every
// value that does not depend on the pictures (shapes, the backwarp grid,
// broadcast constants) once per resolution, and the self-test runs the whole
// graph here as the reference for the Vulkan kernels.
//
// Tensors are dense, row-major, float or int64 (bool results are int64 0/1).
// An op or attribute outside what the models use is an error, never a guess.

#include "veyra/beauty/OnnxLite.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace veyra::lnx::fg {

struct CpuTensor {
    std::vector<int64_t> dims;
    bool isInt = false;
    std::vector<float> f;      // !isInt
    std::vector<int64_t> i;    // isInt

    size_t count() const;
    static CpuTensor floats(std::vector<int64_t> dims, float fill = 0.0f);
    static CpuTensor ints(std::vector<int64_t> dims, int64_t fill = 0);
    static CpuTensor fromOnnx(const ::veyra::beauty::OnnxTensor& tensor, std::string& error, bool& ok);
    double at(size_t index) const { return isInt ? double(i[index]) : double(f[index]); }
};

// One node. `inputs` holds nullptr for omitted optional inputs.
bool evalNode(const ::veyra::beauty::OnnxNode& node, const std::vector<const CpuTensor*>& inputs,
    std::vector<CpuTensor>& outputs, std::string& error);

// Whole graph: initializers + `feeds` -> every value, in node order.
bool evalGraph(const ::veyra::beauty::OnnxModel& model, const std::unordered_map<std::string, CpuTensor>& feeds,
    std::unordered_map<std::string, CpuTensor>& values, std::string& error);

} // namespace veyra::lnx::fg
