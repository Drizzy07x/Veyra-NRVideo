#pragma once

// Native V4L2 capture (capture cards, webcams): mmap streaming with a small
// fixed buffer ring. Formats in order of preference: NV12 (direct GPU
// upload), YUYV (swscale -> NV12, like the Windows YUY2 path), MJPEG
// (libavcodec). Frames carry the driver's colorimetry and the buffer's
// monotonic timestamp. No device is opened until open() is called.

#include <cstdint>
#include <string>
#include <vector>

struct AVBufferPool;
struct AVCodecContext;
struct AVFrame;
struct AVPacket;

namespace veyra::lnx::media {

struct V4l2Device {
    std::string path;
    std::string card;
    std::string driver;
    std::vector<std::string> formats; // "NV12 1920x1080", ...
};

// Lists capture devices and their formats (VIDIOC_QUERYCAP / ENUM_FMT /
// ENUM_FRAMESIZES only; does not start streaming).
std::vector<V4l2Device> listV4l2Devices();

class V4l2Capture {
public:
    enum class Result { Frame, Timeout, Error };

    V4l2Capture() = default;
    ~V4l2Capture();
    V4l2Capture(const V4l2Capture&) = delete;
    V4l2Capture& operator=(const V4l2Capture&) = delete;

    // `spec`: /dev/videoN, optionally "?width=1920&height=1080&fps=60&format=nv12".
    bool open(const std::string& spec, std::string& error);
    void close();
    // Waits up to `timeoutMs` for a frame. On Frame, `out` is a new AVFrame
    // (NV12/YUYV/decoded MJPEG) with colour fields set; `seconds` is the
    // buffer timestamp (CLOCK_MONOTONIC).
    Result read(AVFrame*& out, double& seconds, int timeoutMs);

    uint32_t width() const { return width_; }
    uint32_t height() const { return height_; }
    double fps() const { return fps_; }
    const std::string& description() const { return description_; }

private:
    struct Mapping { void* data = nullptr; size_t length = 0; };
    int fd_ = -1;
    std::vector<Mapping> buffers_;
    uint32_t pixelFormat_ = 0;
    uint32_t width_ = 0, height_ = 0, bytesPerLine_ = 0;
    double fps_ = 0;
    int colorspace_ = 0, quantization_ = 0, ycbcrEnc_ = 0, xferFunc_ = 0;
    AVCodecContext* mjpeg_ = nullptr;
    AVPacket* packet_ = nullptr;
    // NV12 output pictures (YUYV/NV12 capture): reused instead of a fresh multi-megabyte
    // allocation (and its page faults) per frame. Freed once the last picture is released.
    AVBufferPool* pool_ = nullptr;
    int poolStride_ = 0;
    bool streaming_ = false;
    std::string description_;
};

} // namespace veyra::lnx::media
