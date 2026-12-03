#pragma once

// One DXC compute shader as a Vulkan pipeline. The descriptor layout comes
// from SPIR-V reflection, so a ported pass keeps the register contract of its
// D3D12 root signature: b0 carries the root constants (as a uniform block
// written into the command slot's upload ring), t<n>/u<n>/s<n> are bound by
// register number. Bindings a dispatch leaves out get a 1x1 dummy of the
// matching class, the counterpart of the null descriptors the D3D12 passes
// keep in unused heap slots.

#include "gfx/SpirvReflect.h"
#include "gfx/VulkanContext.h"

#include <span>
#include <string>
#include <vector>

namespace veyra::lnx::gfx {

struct PassResource {
    enum class Kind { Srv, Uav, Sampler, Cbv } kind = Kind::Srv;
    uint32_t reg = 0;                       // register number within its class
    VkImageView view = VK_NULL_HANDLE;      // Srv/Uav
    VkImageLayout layout = VK_IMAGE_LAYOUT_GENERAL;
    VkSampler sampler = VK_NULL_HANDLE;     // Sampler
    VkBuffer buffer = VK_NULL_HANDLE;       // Cbv
    VkDeviceSize offset = 0, range = 0;

    static PassResource srv(uint32_t reg, VkImageView v, VkImageLayout l = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
    { PassResource r; r.kind = Kind::Srv; r.reg = reg; r.view = v; r.layout = l; return r; }
    static PassResource uav(uint32_t reg, VkImageView v)
    { PassResource r; r.kind = Kind::Uav; r.reg = reg; r.view = v; r.layout = VK_IMAGE_LAYOUT_GENERAL; return r; }
    // Structured / byte-address buffers (t<n> / u<n> bound as storage buffers).
    static PassResource srvBuffer(uint32_t reg, VkBuffer b, VkDeviceSize offset = 0, VkDeviceSize range = 0)
    { PassResource r; r.kind = Kind::Srv; r.reg = reg; r.buffer = b; r.offset = offset; r.range = range; return r; }
    static PassResource uavBuffer(uint32_t reg, VkBuffer b, VkDeviceSize offset = 0, VkDeviceSize range = 0)
    { PassResource r; r.kind = Kind::Uav; r.reg = reg; r.buffer = b; r.offset = offset; r.range = range; return r; }
    static PassResource samplerAt(uint32_t reg, VkSampler s)
    { PassResource r; r.kind = Kind::Sampler; r.reg = reg; r.sampler = s; return r; }
};

class ComputePass {
public:
    ComputePass() = default;
    ~ComputePass() { destroy(); }
    ComputePass(const ComputePass&) = delete;
    ComputePass& operator=(const ComputePass&) = delete;

    // requiredSubgroupSize: 0 = the driver's choice; otherwise the compute subgroup size the
    // pipeline must run with (VK_EXT_subgroup_size_control, full subgroups).
    bool create(VulkanContext& context, const std::string& spirvPath, std::string& error, uint32_t requiredSubgroupSize = 0);
    void destroy();
    bool valid() const { return pipeline_ != VK_NULL_HANDLE; }

    // Records pipeline bind + push descriptors + dispatch. `constants` is the
    // same float array the D3D12 pass passes as root constants (b0).
    bool dispatch(const CommandFrame& frame, std::span<const PassResource> resources,
        const void* constants, size_t constantBytes, uint32_t groupsX, uint32_t groupsY, uint32_t groupsZ = 1);

    // Same binding, dispatch arguments (x, y, z uint32) read from `args` at `offset`
    // (VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT): the counterpart of ExecuteIndirect.
    bool dispatchIndirect(const CommandFrame& frame, std::span<const PassResource> resources,
        const void* constants, size_t constantBytes, VkBuffer args, VkDeviceSize offset);

    const ReflectedShader& reflection() const { return reflection_; }
    const std::string& name() const { return name_; }

private:
    bool createDummies(std::string& error);
    bool bind(const CommandFrame& frame, std::span<const PassResource> resources, const void* constants, size_t constantBytes);

    VulkanContext* context_ = nullptr;
    std::string name_;
    ReflectedShader reflection_;
    VkShaderModule module_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout setLayout_ = VK_NULL_HANDLE;
    VkPipelineLayout layout_ = VK_NULL_HANDLE;
    VkPipeline pipeline_ = VK_NULL_HANDLE;
    struct Dummy {
        SampledKind kind;
        VkImageViewType viewType;
        Image image;
    };
    const Image* dummyFor(SampledKind kind, VkImageViewType viewType) const;

    VkSampler dummySampler_ = VK_NULL_HANDLE;
    Buffer dummyBuffer_; // zeroed storage buffer for unbound structured / raw buffers
    std::vector<Dummy> dummies_; // one per (numeric type, dimension) the shader declares
    bool dummiesReady_ = false;
};

} // namespace veyra::lnx::gfx
