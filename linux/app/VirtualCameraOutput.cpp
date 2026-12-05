// SPDX-License-Identifier: GPL-3.0-only
#include "app/VirtualCameraOutput.h"

#include "common/Log.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <format>

#include <fcntl.h>
#include <linux/videodev2.h>
#include <sys/ioctl.h>
#include <unistd.h>

namespace veyra::lnx::app {
namespace {

constexpr const char* kComponent = "virtual-camera";

int xioctl(int fd, unsigned long request, void* arg)
{
    int r;
    do r = ioctl(fd, request, arg);
    while (r < 0 && errno == EINTR);
    return r;
}

bool isLoopback(int fd, std::string& card)
{
    v4l2_capability cap{};
    if (xioctl(fd, VIDIOC_QUERYCAP, &cap) < 0) return false;
    card = reinterpret_cast<const char*>(cap.card);
    return std::string_view(reinterpret_cast<const char*>(cap.driver)) == "v4l2 loopback";
}

} // namespace

std::vector<LoopbackDevice> listLoopbackDevices()
{
    std::vector<LoopbackDevice> out;
    std::error_code ec;
    for (const auto& entry : std::filesystem::directory_iterator("/dev", ec)) {
        const std::string name = entry.path().filename().string();
        if (name.rfind("video", 0) != 0) continue;
        const int fd = ::open(entry.path().c_str(), O_RDWR | O_NONBLOCK | O_CLOEXEC);
        if (fd < 0) continue;
        std::string card;
        if (isLoopback(fd, card)) out.push_back({entry.path().string(), card});
        ::close(fd);
    }
    std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) { return a.path < b.path; });
    return out;
}

bool VirtualCameraOutput::create(gfx::VulkanContext& context, const std::string& shaderDir, std::string& error)
{
    sink_ = [this](const uint8_t* nv12, uint32_t w, uint32_t h, PresentReadback::Clock::time_point) { enqueue(nv12, w, h); };
    ready_ = readback_.create(context, shaderDir, error);
    return ready_;
}

void VirtualCameraOutput::destroy()
{
    stop();
    readback_.destroy();
    ready_ = false;
}

bool VirtualCameraOutput::start(const VirtualCameraOptions& options, std::string& error)
{
    if (!ready_) {
        error = "virtual camera has no GPU";
        return false;
    }
    if (armed_) return true;
    // After a failure (armed_ cleared by fail()) the writer may still wait and the device is
    // still open: stop the thread and close the old handle before opening a new one.
    {
        std::lock_guard lock(mutex_);
        stopping_ = true;
    }
    wake_.notify_all();
    if (thread_.joinable()) thread_.join();
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    options_ = options;
    if (options_.device.empty()) {
        const auto devices = listLoopbackDevices();
        if (devices.empty()) {
            error = "no v4l2loopback device (load it with: sudo modprobe v4l2loopback card_label=\"Veyra Virtual Camera\" "
                    "exclusive_caps=1)";
            return false;
        }
        options_.device = devices.front().path;
    }
    const int fd = ::open(options_.device.c_str(), O_RDWR | O_CLOEXEC);
    if (fd < 0) {
        error = std::format("open {}: {}", options_.device, std::strerror(errno));
        return false;
    }
    std::string card;
    if (!isLoopback(fd, card)) {
        ::close(fd);
        error = options_.device + " is not a v4l2loopback device";
        return false;
    }
    fd_ = fd;
    fdW_ = fdH_ = 0;
    {
        std::lock_guard lock(mutex_);
        status_ = {};
        status_.active = true;
        status_.device = options_.device + " (" + card + ")";
        stopping_ = false;
        haveLatest_ = false;
    }
    readback_.reset();
    outW_ = 0;
    armed_ = true;
    thread_ = std::thread([this] { writer(); });
    log::info(kComponent, "on: " + status_.device);
    return true;
}

void VirtualCameraOutput::stop()
{
    if (armed_.exchange(false)) {
        readback_.reset(); // pending conversions are not wanted any more
        std::lock_guard lock(mutex_);
        stopping_ = true;
        status_.active = false;
    }
    wake_.notify_all();
    if (thread_.joinable()) thread_.join();
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
        log::info(kComponent, std::format("off: {} frames, {} superseded", status_.frames, status_.dropped));
    }
}

VirtualCameraStatus VirtualCameraOutput::status() const
{
    std::lock_guard lock(mutex_);
    return status_;
}

void VirtualCameraOutput::fail(const std::string& error)
{
    log::error(kComponent, error);
    std::lock_guard lock(mutex_);
    status_.failed = true;
    status_.error = error;
    status_.active = false;
    stopping_ = true;
    armed_ = false;
    wake_.notify_all();
}

void VirtualCameraOutput::record(const gfx::CommandFrame& frame, gfx::Image& display)
{
    if (!armed_ || !ready_ || !display.width || !display.height) return;
    const uint32_t h = std::max<uint32_t>(2, options_.height & ~1u);
    const double aspect = double(display.width) / display.height;
    if (!outW_) outW_ = std::clamp<uint32_t>(uint32_t(std::lround(h * aspect / 2.0)) * 2u, 2u, 7680u);
    const uint32_t w = outW_;
    if (!readback_.record(frame, display, w, h, sink_)) fail("virtual camera conversion failed");
}

void VirtualCameraOutput::enqueue(const uint8_t* nv12, uint32_t width, uint32_t height)
{
    const size_t bytes = size_t(width) * height * 3 / 2;
    {
        std::lock_guard lock(mutex_);
        if (stopping_) return;
        if (haveLatest_) ++status_.dropped; // the writer is behind: newest frame wins
        latest_.resize(bytes);
        std::memcpy(latest_.data(), nv12, bytes);
        latestW_ = width;
        latestH_ = height;
        haveLatest_ = true;
    }
    wake_.notify_one();
}

bool VirtualCameraOutput::configure(uint32_t width, uint32_t height, std::string& error)
{
    v4l2_format format{};
    format.type = V4L2_BUF_TYPE_VIDEO_OUTPUT;
    format.fmt.pix.width = width;
    format.fmt.pix.height = height;
    format.fmt.pix.pixelformat = V4L2_PIX_FMT_NV12;
    format.fmt.pix.field = V4L2_FIELD_NONE;
    format.fmt.pix.bytesperline = width;
    format.fmt.pix.sizeimage = width * height * 3 / 2;
    format.fmt.pix.colorspace = V4L2_COLORSPACE_REC709;
    format.fmt.pix.quantization = V4L2_QUANTIZATION_LIM_RANGE;
    if (xioctl(fd_, VIDIOC_S_FMT, &format) < 0) {
        error = std::format("set NV12 {}x{} on {}: {}", width, height, options_.device, std::strerror(errno));
        return false;
    }
    if (format.fmt.pix.width != width || format.fmt.pix.height != height || format.fmt.pix.pixelformat != V4L2_PIX_FMT_NV12) {
        error = std::format("{} accepted {}x{} instead of NV12 {}x{} (in use by a reader with another format?)", options_.device,
            format.fmt.pix.width, format.fmt.pix.height, width, height);
        return false;
    }
    v4l2_streamparm parm{};
    parm.type = V4L2_BUF_TYPE_VIDEO_OUTPUT;
    parm.parm.output.timeperframe = {1, std::max<uint32_t>(1, options_.fps)};
    xioctl(fd_, VIDIOC_S_PARM, &parm); // advisory; v4l2loopback keeps going without it
    fdW_ = width;
    fdH_ = height;
    std::lock_guard lock(mutex_);
    status_.width = width;
    status_.height = height;
    log::info(kComponent, std::format("{} NV12 {}x{} @ {} fps", options_.device, width, height, options_.fps));
    return true;
}

void VirtualCameraOutput::writer()
{
    for (;;) {
        uint32_t w = 0, h = 0;
        {
            std::unique_lock lock(mutex_);
            wake_.wait(lock, [&] { return stopping_ || haveLatest_; });
            if (stopping_) break;
            writing_.swap(latest_);
            w = latestW_;
            h = latestH_;
            haveLatest_ = false;
        }
        std::string error;
        if ((w != fdW_ || h != fdH_) && !configure(w, h, error)) {
            fail(error);
            break;
        }
        const size_t bytes = size_t(w) * h * 3 / 2;
        size_t done = 0;
        while (done < bytes) {
            const ssize_t n = ::write(fd_, writing_.data() + done, bytes - done);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) {
                error = std::format("write to {}: {}", options_.device, std::strerror(errno));
                break;
            }
            done += size_t(n);
        }
        if (!error.empty()) {
            fail(error);
            break;
        }
        std::lock_guard lock(mutex_);
        ++status_.frames;
    }
}

} // namespace veyra::lnx::app
