#pragma once

#include <string>

namespace veyra::lnx::app {

// `veyra --probe <file>`: streams, packet counts and time span per stream, and
// the decoded audio level (RMS / peak, dBFS) - used to check exports and
// recordings without an ffprobe binary. Returns 0 when the file opens.
int runProbe(const std::string& path);

} // namespace veyra::lnx::app
