#pragma once

// Minimal SPIR-V reflection for DXC compute shaders: enough to rebuild the
// descriptor layout the D3D12 root signature described (t/u/b/s registers,
// shifted into one set by linux/CMakeLists.txt) and the thread-group size.

#include <vulkan/vulkan.h>

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace veyra::lnx::gfx {

enum class SampledKind : uint8_t { Float, Uint, Sint };

struct ReflectedBinding {
    uint32_t set = 0;
    uint32_t binding = 0;
    VkDescriptorType type = VK_DESCRIPTOR_TYPE_MAX_ENUM;
    SampledKind sampled = SampledKind::Float; // images only
    VkImageViewType viewType = VK_IMAGE_VIEW_TYPE_2D; // images only (from Dim/Arrayed)
    uint32_t uniformBytes = 0;                // uniform buffers: declared block size
    std::string name;
};

struct ReflectedShader {
    std::array<uint32_t, 3> localSize{1, 1, 1};
    std::vector<ReflectedBinding> bindings; // sorted by (set, binding)
};

bool reflectSpirv(const std::vector<uint32_t>& words, ReflectedShader& out, std::string& error);

// D3D register name for a shifted binding ("t12", "u0", ...), for logs.
std::string registerName(uint32_t binding);

} // namespace veyra::lnx::gfx
