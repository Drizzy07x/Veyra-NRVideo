#pragma once

// Practical-RIFE (hzwer, MIT) frame interpolation network on Vulkan compute:
// the Linux counterpart of the network half of RifeDmlBackend. The ONNX
// export (vs-mlrt v2 layout) is read with the shared OnnxLite reader and
// planned for one input size (RifePlan); the kernels are shaders/RifeNet*.hlsl.
//
// Input: one storage buffer [1, 7, H, W] float = img0 RGB, img1 RGB,
// timestep plane, planar in [0, 1] (shaders/RifePack.hlsl writes it).
// Output: [1, 3, H, W] float, the picture at the timestep
// (shaders/RifeUnpack.hlsl reads it). H and W are multiples of 64.

#include "fg/RifePlan.h"
#include "gfx/ComputePass.h"
#include "gfx/VulkanContext.h"

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace veyra::lnx::fg {

struct StepTiming {
    std::string kind;      // "conv", "deconv", "resize", "grid", "eltwise"
    uint32_t count = 0;
    double ms = 0;
    uint64_t macs = 0;
};

// What the next run may take from the previous one (the feature encoder runs per picture):
//   None   both pictures are new;
//   Shift  the earlier picture is the previous run's later one (consecutive pairs);
//   Same   both pictures are the previous run's (another timestep of the same pair).
enum class EncoderReuse { None, Shift, Same };

class RifeNet {
public:
    RifeNet();
    ~RifeNet();
    RifeNet(const RifeNet&) = delete;
    RifeNet& operator=(const RifeNet&) = delete;

    // scale: Practical-RIFE's flow scale (1, 0.5, 0.25; fg/RifeScale.h). height and width are
    // multiples of 64 / scale.
    bool initialize(gfx::VulkanContext& context, const std::string& shaderDir, const std::filesystem::path& model,
        uint32_t height, uint32_t width, std::string& error, float scale = 1.0f);
    void shutdown();
    bool ready() const;

    uint32_t height() const;
    uint32_t width() const;
    const Plan& plan() const;
    const std::string& modelName() const;
    VkBuffer inputBuffer() const;
    VkBuffer outputBuffer() const;

    // Records the network. The caller makes its writes of the input buffer visible to
    // compute shaders first; the output is visible to compute shaders and transfers
    // when this returns (a barrier closes the recording).
    bool record(const gfx::CommandFrame& frame);
    // Steps [begin, end) of the plan only (playback spreads one run over several frames);
    // the same visibility rules as record() at both ends.
    bool recordSteps(const gfx::CommandFrame& frame, size_t begin, size_t end);
    size_t stepCount() const;
    // Applies to the runs recorded after it, until changed. Only valid when the previous run
    // completed all its encoder steps on the pictures the caller says.
    void setEncoderReuse(EncoderReuse reuse);
    bool encoderReusable() const;

    // GPU timestamps around every step of the next record() calls (tests, --bench).
    void setProfiling(bool enabled);
    // A recorded command buffer was dropped without submission: the next record() uploads the
    // constants again (the upload it carried never ran).
    void forgetUploads();
    // After the profiled submission completed: time per step kind, and the total.
    bool readTimings(std::vector<StepTiming>& kinds, double& totalMs);
    // Same submission: milliseconds per plan step (plan().steps order).
    bool readStepTimings(std::vector<double>& stepMs);
    // Non-blocking variant: false while the profiled submission has not completed.
    bool pollStepTimings(std::vector<double>& stepMs);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Finds a RIFE model file (e.g. "rife_v4.26.onnx") in the model folders
// (beauty/ModelPaths.h order, plus a "rife" subfolder of each).
std::filesystem::path locateRifeModel(const std::string& fileName);

} // namespace veyra::lnx::fg
