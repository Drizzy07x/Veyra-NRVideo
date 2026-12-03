#pragma once

#include "gfx/VulkanContext.h"

#include <string>

namespace veyra::lnx::app {

// RIFE network on Vulkan against the CPU evaluation of the same model file;
// `bench` adds a timed 1920x1088 run on hardware devices. Skipped (0 failures)
// when no RIFE model is installed. Returns the failure count.
int runFgSelfTests(gfx::VulkanContext& ctx, const std::string& shaderDir, bool bench);

} // namespace veyra::lnx::app
