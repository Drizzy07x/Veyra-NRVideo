#include "common/Log.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <mutex>

#include <sys/syscall.h>
#include <unistd.h>

namespace veyra::lnx::log {
namespace {

std::mutex g_mutex;
std::FILE* g_file = nullptr;
std::atomic<bool> g_verbose{false};

std::string timestampUtc()
{
    using namespace std::chrono;
    const auto now = system_clock::now();
    const auto ms = duration_cast<milliseconds>(now.time_since_epoch()).count() % 1000;
    const std::time_t t = system_clock::to_time_t(now);
    std::tm tm{};
    gmtime_r(&t, &tm);
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "%04d-%02d-%02dT%02d:%02d:%02d.%03lldZ",
        tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday, tm.tm_hour, tm.tm_min, tm.tm_sec,
        static_cast<long long>(ms));
    return buffer;
}

const char* levelName(Level level)
{
    switch (level) {
    case Level::Trace: return "TRACE";
    case Level::Info: return "INFO ";
    case Level::Warn: return "WARN ";
    case Level::Error: return "ERROR";
    }
    return "?    ";
}

} // namespace

bool openFile(const std::string& path)
{
    std::error_code ec;
    const auto parent = std::filesystem::path(path).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent, ec);
    std::FILE* file = std::fopen(path.c_str(), "a");
    if (!file) {
        std::fprintf(stderr, "[log] cannot open %s\n", path.c_str());
        return false;
    }
    std::setvbuf(file, nullptr, _IOLBF, 0);   // whole lines reach the file (crashes keep the lead-up)
    std::lock_guard lock(g_mutex);
    if (g_file) std::fclose(g_file);
    g_file = file;
    return true;
}

void closeFile()
{
    std::lock_guard lock(g_mutex);
    if (g_file) std::fclose(g_file);
    g_file = nullptr;
}

void setVerbose(bool verbose) { g_verbose = verbose; }

void write(Level level, const char* component, const std::string& message)
{
    if (level == Level::Trace && !g_verbose) return;
    const std::string line = timestampUtc() + " t=" + std::to_string(::syscall(SYS_gettid)) +
        " [" + levelName(level) + "] [" + component + "] " + message + "\n";
    std::lock_guard lock(g_mutex);
    std::fputs(line.c_str(), level >= Level::Warn ? stderr : stdout);
    if (g_file) {
        std::fputs(line.c_str(), g_file);
        if (level >= Level::Warn) std::fflush(g_file);
    }
}

} // namespace veyra::lnx::log
