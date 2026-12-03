#pragma once

#include "gfx/VulkanContext.h"

#include <string>

namespace veyra::lnx::app {

// Returns the number of failed checks (0 = all passed).
int runEffectSelfTests(gfx::VulkanContext& context, const std::string& shaderDir);

} // namespace veyra::lnx::app
