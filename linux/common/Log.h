#pragma once

// Linux logger. Same line shape as the Windows veyra::Logger so the two logs
// read and grep alike:
//   <UTC ISO8601 ms> t=<tid> [LEVEL] [component] message
// The Windows logger pulls in the D3D12 frame-trace types, so the Linux path
// keeps this small one until those are split out.

#include <string>

namespace veyra::lnx::log {

enum class Level { Trace, Info, Warn, Error };

// Optional file sink (appends). Console output is always on.
bool openFile(const std::string& path);
void closeFile();
void setVerbose(bool verbose); // Trace lines are dropped unless verbose

void write(Level level, const char* component, const std::string& message);
inline void trace(const char* c, const std::string& m) { write(Level::Trace, c, m); }
inline void info(const char* c, const std::string& m) { write(Level::Info, c, m); }
inline void warn(const char* c, const std::string& m) { write(Level::Warn, c, m); }
inline void error(const char* c, const std::string& m) { write(Level::Error, c, m); }

} // namespace veyra::lnx::log
