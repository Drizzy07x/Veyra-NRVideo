#pragma once

#include <cstdint>
#include <string>

namespace veyra::lnx::app {

int runSelfTest(const std::string& shaderDir, bool validation);
int runBench(const std::string& shaderDir, const std::string& path, uint64_t maxFrames, bool validation);

} // namespace veyra::lnx::app
