#pragma once

#include "gfx/VulkanContext.h"

#include <string>

namespace veyra::lnx::app {

// Beauty networks against a CPU evaluation of the same model files; skipped
// (0 failures) when the models are not installed. Returns the failure count.
int runBeautySelfTests(gfx::VulkanContext& ctx, const std::string& shaderDir);

} // namespace veyra::lnx::app
