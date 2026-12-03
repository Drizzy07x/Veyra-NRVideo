#pragma once

// Execution plan of a Practical-RIFE ONNX export (vs-mlrt v2 layout: one
// input [1, 7, H, W] = img0, img1, timestep; output [1, 3, H, W]) for one
// fixed input size.
//
// Everything that does not depend on the pictures is folded on the CPU with
// OnnxEval: tensor shapes, the backwarp base grid, broadcast constants.
// What is left becomes a list of GPU steps over 4-D strided views:
//   - activations live in one fp16 arena; a region is reused once the last
//     step reading it has run (greedy, by size);
//   - Reshape / Split / Transpose / Slice / zero Pad are views, never copies;
//   - Concat along channels is free: an operand is a list of up to
//     kMaxParts channel ranges ("parts"), each its own strided view, and the
//     consumers (Conv, ConvTranspose, Resize, GridSample) read the parts;
//   - Conv -> [Mul(per-channel beta) -> Add(residual)] -> LeakyRelu is one
//     step, ConvTranspose -> DepthToSpace(CRD, 2) is one step;
//   - GridSample whose grid is "base grid + flow * scale" computes the grid
//     from the flow in the shader (fp32), so the grid is never stored;
//   - steps whose results nobody reads are dropped.
// The model input and output are fp32 buffers of their own (RifePack /
// RifeUnpack read and write them).

#include "veyra/beauty/OnnxLite.h"

#include <cstdint>
#include <string>
#include <vector>

namespace veyra::lnx::fg {

enum class Space : uint32_t {
    Arena = 0,      // fp16 activations
    Constants = 1,  // fp32 weights, biases, folded tensors
    Input = 2,      // fp32 model input [1, 7, H, W]
    Output = 3,     // fp32 model output [1, 3, H, W]
    Warp = 4,       // Resize operand part only: computed on read by the step's warp
                    // (offset = n << 16 | first channel of the warped tensor)
    Upsample = 5,   // Resize operand part only: computed on read by the step's upsample
                    // (offset = first channel of the upsampled tensor)
};

// Offsets and strides in elements of the view's space.
struct TensorView {
    Space space = Space::Arena;
    uint32_t storage = 0;   // planning only (Arena): which region
    uint64_t offset = 0;
    int64_t dims[4]{1, 1, 1, 1};
    int64_t strides[4]{0, 0, 0, 0};

    uint64_t count() const { return uint64_t(dims[0] * dims[1] * dims[2] * dims[3]); }
    bool contiguous() const;
    static TensorView dense(Space space, uint32_t storage, uint64_t offset, const int64_t dims[4]);
};

// A tensor made of channel ranges (axis 1). parts[k].dims equal `dims` except dims[1].
struct Operand {
    static constexpr uint32_t kMaxParts = 8;
    std::vector<TensorView> parts;
    int64_t dims[4]{1, 1, 1, 1};
};

enum class StepOp : uint32_t {
    Conv,          // + bias, optional beta * y + residual, optional LeakyRelu
    Deconv,        // ConvTranspose + bias, optional depth-to-space
    Resize,        // bilinear
    GridSample,    // bilinear; grid view [N, Ho, Wo, 2], or base grid + flow * scale
    Eltwise,       // unary / binary / copy / depth-to-space
};

enum class EltwiseCode : uint32_t {
    Copy = 0, Add = 1, Sub = 2, Mul = 3, Div = 4,
    Neg = 5, Reciprocal = 6, Sigmoid = 7, LeakyRelu = 8, Relu = 9,
    DepthToSpaceCrd = 10, DepthToSpaceDcr = 11,
    MulAdd = 12,   // a * b + c
};

struct PlanStep {
    StepOp op = StepOp::Eltwise;
    std::string name;                 // ONNX node name (last fused node)
    Operand source;                   // Conv / Deconv / Resize / GridSample input
    TensorView in[3];                 // Eltwise: a, b, c; Conv: in[1] = residual; GridSample: in[1] = grid or flow
    uint32_t inputCount = 1;          // Eltwise operands
    TensorView out;                   // dense, or a slice of a dense tensor (Concat outside axis 1)
    // Eltwise: a second dense output, out * scale2 (a constant view broadcast to out's dims),
    // for a Mul by a constant that reads this step's result.
    bool second = false;
    TensorView out2, scale2;

    // Conv / Deconv: weights packed [ceil(M / 16)][C][K][K][16] (zero padded) at weightOffset;
    // bias[M] at biasOffset, beta[M] at betaOffset (all in the Constants space).
    uint64_t weightOffset = 0, biasOffset = 0, betaOffset = 0;
    uint32_t kernel = 0, stride = 1, pad = 0;
    bool residual = false, leaky = false;
    bool depthToSpace = false;        // Deconv: out is the DepthToSpace CRD 2x result
    float alpha = 0.0f;               // LeakyRelu slope

    EltwiseCode code = EltwiseCode::Copy;
    uint32_t blocksize = 0;           // depth-to-space

    float scaleY = 1, scaleX = 1;     // Resize: ONNX scales (out / in); GridSample flow grid: flow scale
    bool alignCorners = false;        // Resize (align_corners mode) / GridSample
    bool border = true;               // GridSample padding: border (else zeros)
    bool flowGrid = false;            // GridSample: in[1] is the flow [N, 2, Ho, Wo]

    // Resize: a flow-grid GridSample folded into this step (its output was only read here):
    // source parts in Space::Warp are sampled from warpSource at base grid + warpFlow * scale.
    bool hasWarp = false;
    Operand warpSource;
    TensorView warpFlow;
    float warpScaleX = 1, warpScaleY = 1;
    bool warpAlign = false, warpBorder = true;
    // Resize: an upsampling Resize folded into this step for some channels: parts in
    // Space::Upsample are bilinear samples of upSource (half_pixel, scales upScaleX/Y).
    bool hasUpsample = false;
    Operand upSource;
    float upScaleX = 1, upScaleY = 1;

    uint64_t macs = 0;                // multiply-adds (Conv / Deconv), for reporting
    bool encoder = false;             // batch n depends only on picture n (the feature encoder)
};

// Encoder outputs that later steps read: after a run on (A, B), batch 1 (B's features) can be
// moved to batch 0 for a run on (B, C), so the encoder only computes C (RifeNet EncoderReuse).
struct BatchCarry {
    uint64_t from = 0, to = 0, elements = 0;   // arena offsets, fp16 elements
};

struct Plan {
    uint32_t height = 0, width = 0;    // model input size
    uint64_t arenaElements = 0;        // fp16 activation arena
    std::vector<float> constants;      // Constants space
    std::vector<PlanStep> steps;
    TensorView input, output;          // dense, Input / Output spaces
    std::vector<BatchCarry> encoderCarry;
    bool encoderReusable = false;      // encoder steps are Conv / Deconv with batch 2 only
    uint64_t totalMacs = 0;
    std::string summary;
};

// `height` / `width`: the model input size (the RIFE exports pad internally to
// their own multiple; Veyra passes multiples of 64 so that padding is zero).
bool buildPlan(const ::veyra::beauty::OnnxModel& model, uint32_t height, uint32_t width, Plan& plan, std::string& error);

} // namespace veyra::lnx::fg
