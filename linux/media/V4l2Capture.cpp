#include "media/V4l2Capture.h"

#include "common/Log.h"

#include <linux/videodev2.h>
#include <fcntl.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavutil/buffer.h>
#include <libavutil/frame.h>
}

#include <algorithm>
#include <cmath>
#include <tuple>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <format>
#include <map>

namespace veyra::lnx::media {
namespace {
constexpr const char* kComponent = "v4l2";
constexpr uint32_t kBufferCount = 4;

void yuyvToNv12(const uint8_t* src, size_t srcStride, uint32_t width, uint32_t height, uint8_t* luma, int lumaStride,
    uint8_t* chroma, int chromaStride)
{
    const uint32_t pairs = width / 2;
    for (uint32_t y = 0; y + 1 < height; y += 2) {
        const uint8_t* __restrict a = src + size_t(y) * srcStride;
        const uint8_t* __restrict b = a + srcStride;
        uint8_t* __restrict la = luma + size_t(y) * lumaStride;
        uint8_t* __restrict lb = la + lumaStride;
        uint8_t* __restrict c = chroma + size_t(y / 2) * chromaStride;
        for (uint32_t x = 0; x < pairs; ++x) {
            la[2 * x] = a[4 * x];
            la[2 * x + 1] = a[4 * x + 2];
            lb[2 * x] = b[4 * x];
            lb[2 * x + 1] = b[4 * x + 2];
            c[2 * x] = uint8_t((a[4 * x + 1] + b[4 * x + 1] + 1) >> 1);
            c[2 * x + 1] = uint8_t((a[4 * x + 3] + b[4 * x + 3] + 1) >> 1);
        }
    }
    if (height & 1) {   // odd height: the last row's chroma alone
        const uint32_t y = height - 1;
        const uint8_t* a = src + size_t(y) * srcStride;
        uint8_t* l = luma + size_t(y) * lumaStride;
        uint8_t* c = chroma + size_t(y / 2) * chromaStride;
        for (uint32_t x = 0; x < pairs; ++x) {
            l[2 * x] = a[4 * x];
            l[2 * x + 1] = a[4 * x + 2];
            c[2 * x] = a[4 * x + 1];
            c[2 * x + 1] = a[4 * x + 3];
        }
    }
}

int xioctl(int fd, unsigned long request, void* arg)
{
    int r;
    do r = ioctl(fd, request, arg);
    while (r == -1 && errno == EINTR);
    return r;
}

std::string fourcc(uint32_t f)
{
    std::string s(4, ' ');
    for (int i = 0; i < 4; ++i) s[i] = char((f >> (8 * i)) & 0xFF);
    return s;
}

// A positive number from the capture spec; 0 when missing or malformed (never throws: the spec
// is parsed again on every stream restart, on the decode thread).
double queryNumber(const std::map<std::string, std::string>& query, const char* key)
{
    const auto it = query.find(key);
    if (it == query.end()) return 0;
    char* end = nullptr;
    const double v = std::strtod(it->second.c_str(), &end);
    return end != it->second.c_str() && *end == '\0' && v > 0 && v < 100000 ? v : 0;
}

struct CaptureMode {
    uint32_t width = 0, height = 0;
    double fps = 0;
};

// The mode to use when the spec gives none. A driver's default is often its largest mode at a low
// rate (an UltraSemi card: 2560x1600 at 30 fps, scaling and stretching a 1080p60 console). Prefer
// the highest frame rate, then exactly 1920x1080, then the largest 16:9 mode up to 1080p, then
// the largest other mode up to 1080p.
CaptureMode bestMode(int fd, uint32_t pixelFormat)
{
    CaptureMode best;
    auto rank = [](const CaptureMode& m) {
        const bool fullHd = m.width == 1920 && m.height == 1080;
        const bool wide = m.width * 9 == m.height * 16;
        const bool fits = uint64_t(m.width) * m.height <= 1920ull * 1080;
        return std::tuple(int(std::lround(m.fps)), fullHd, fits && wide, fits, fits ? uint64_t(m.width) * m.height : 0ull);
    };
    v4l2_frmsizeenum size{};
    size.pixel_format = pixelFormat;
    for (size.index = 0; xioctl(fd, VIDIOC_ENUM_FRAMESIZES, &size) == 0; ++size.index) {
        if (size.type != V4L2_FRMSIZE_TYPE_DISCRETE) return {};   // stepwise: keep the driver's choice
        CaptureMode m{size.discrete.width, size.discrete.height, 0};
        v4l2_frmivalenum interval{};
        interval.pixel_format = pixelFormat;
        interval.width = m.width;
        interval.height = m.height;
        for (interval.index = 0; xioctl(fd, VIDIOC_ENUM_FRAMEINTERVALS, &interval) == 0; ++interval.index)
            if (interval.type == V4L2_FRMIVAL_TYPE_DISCRETE && interval.discrete.numerator)
                m.fps = std::max(m.fps, double(interval.discrete.denominator) / interval.discrete.numerator);
        if (m.fps > 0 && (best.width == 0 || rank(m) > rank(best))) best = m;
    }
    return best;
}

std::map<std::string, std::string> parseQuery(const std::string& spec, std::string& path)
{
    std::map<std::string, std::string> q;
    const auto mark = spec.find('?');
    path = spec.substr(0, mark);
    if (path.rfind("v4l2://", 0) == 0) path = path.substr(7);
    if (mark == std::string::npos) return q;
    std::string rest = spec.substr(mark + 1);
    size_t pos = 0;
    while (pos < rest.size()) {
        const size_t amp = rest.find('&', pos);
        const std::string kv = rest.substr(pos, amp == std::string::npos ? std::string::npos : amp - pos);
        const size_t eq = kv.find('=');
        if (eq != std::string::npos) q[kv.substr(0, eq)] = kv.substr(eq + 1);
        if (amp == std::string::npos) break;
        pos = amp + 1;
    }
    return q;
}

void setColor(AVFrame* f, int colorspace, int quantization, int ycbcr, int xfer, uint32_t height)
{
    // V4L2 colorimetry -> FFmpeg tags; the shared resolveFrameColor() takes it from there.
    const bool sd = height <= 576;
    int matrix = ycbcr == V4L2_YCBCR_ENC_DEFAULT ? (colorspace == V4L2_COLORSPACE_REC709 ? V4L2_YCBCR_ENC_709
        : colorspace == V4L2_COLORSPACE_BT2020 ? V4L2_YCBCR_ENC_BT2020
        : colorspace == V4L2_COLORSPACE_SMPTE170M || colorspace == V4L2_COLORSPACE_470_SYSTEM_BG ? V4L2_YCBCR_ENC_601
        : sd ? V4L2_YCBCR_ENC_601 : V4L2_YCBCR_ENC_709) : ycbcr;
    f->colorspace = matrix == V4L2_YCBCR_ENC_601 ? AVCOL_SPC_SMPTE170M
                  : matrix == V4L2_YCBCR_ENC_BT2020 ? AVCOL_SPC_BT2020_NCL : AVCOL_SPC_BT709;
    // V4L2 default quantization for Y'CbCr is limited, except the JPEG
    // colorspace; a decoded MJPEG frame keeps the range its decoder reported.
    if (f->color_range == AVCOL_RANGE_UNSPECIFIED) {
        const bool full = quantization == V4L2_QUANTIZATION_FULL_RANGE ||
            (quantization == V4L2_QUANTIZATION_DEFAULT && colorspace == V4L2_COLORSPACE_JPEG);
        f->color_range = full ? AVCOL_RANGE_JPEG : AVCOL_RANGE_MPEG;
    }
    f->color_trc = xfer == V4L2_XFER_FUNC_SMPTE2084 ? AVCOL_TRC_SMPTE2084 : AVCOL_TRC_BT709;
    f->color_primaries = colorspace == V4L2_COLORSPACE_BT2020 ? AVCOL_PRI_BT2020
                       : matrix == V4L2_YCBCR_ENC_601 ? AVCOL_PRI_SMPTE170M : AVCOL_PRI_BT709;
}
} // namespace

std::vector<V4l2Device> listV4l2Devices()
{
    std::vector<V4l2Device> out;
    std::error_code ec;
    std::vector<std::string> paths;
    for (const auto& e : std::filesystem::directory_iterator("/dev", ec))
        if (e.path().filename().string().rfind("video", 0) == 0) paths.push_back(e.path().string());
    std::sort(paths.begin(), paths.end());
    for (const auto& path : paths) {
        const int fd = ::open(path.c_str(), O_RDWR | O_NONBLOCK);
        if (fd < 0) continue;
        v4l2_capability cap{};
        if (xioctl(fd, VIDIOC_QUERYCAP, &cap) == 0) {
            const uint32_t caps = cap.capabilities & V4L2_CAP_DEVICE_CAPS ? cap.device_caps : cap.capabilities;
            if ((caps & V4L2_CAP_VIDEO_CAPTURE) && (caps & V4L2_CAP_STREAMING)) {
                V4l2Device d{path, reinterpret_cast<const char*>(cap.card), reinterpret_cast<const char*>(cap.driver), {}};
                v4l2_fmtdesc fmt{};
                fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
                for (fmt.index = 0; xioctl(fd, VIDIOC_ENUM_FMT, &fmt) == 0; ++fmt.index) {
                    v4l2_frmsizeenum size{};
                    size.pixel_format = fmt.pixelformat;
                    uint32_t bestW = 0, bestH = 0;
                    for (size.index = 0; xioctl(fd, VIDIOC_ENUM_FRAMESIZES, &size) == 0; ++size.index) {
                        const uint32_t w = size.type == V4L2_FRMSIZE_TYPE_DISCRETE ? size.discrete.width : size.stepwise.max_width;
                        const uint32_t h = size.type == V4L2_FRMSIZE_TYPE_DISCRETE ? size.discrete.height : size.stepwise.max_height;
                        if (uint64_t(w) * h > uint64_t(bestW) * bestH) { bestW = w; bestH = h; }
                    }
                    d.formats.push_back(std::format("{} up to {}x{}", fourcc(fmt.pixelformat), bestW, bestH));
                }
                out.push_back(std::move(d));
            }
        }
        ::close(fd);
    }
    return out;
}

V4l2Capture::~V4l2Capture() { close(); }

void V4l2Capture::close()
{
    if (fd_ >= 0 && streaming_) {
        v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        xioctl(fd_, VIDIOC_STREAMOFF, &type);
    }
    streaming_ = false;
    for (auto& b : buffers_)
        if (b.data && b.data != MAP_FAILED) munmap(b.data, b.length);
    buffers_.clear();
    if (fd_ >= 0) {
        v4l2_requestbuffers req{};
        req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        req.memory = V4L2_MEMORY_MMAP;
        req.count = 0;
        xioctl(fd_, VIDIOC_REQBUFS, &req);
        ::close(fd_);
    }
    fd_ = -1;
    avcodec_free_context(&mjpeg_);
    av_packet_free(&packet_);
    av_buffer_pool_uninit(&pool_);
}

bool V4l2Capture::open(const std::string& spec, std::string& error)
{
    close();
    std::string path;
    const auto query = parseQuery(spec, path);
    fd_ = ::open(path.c_str(), O_RDWR | O_NONBLOCK);
    if (fd_ < 0) {
        error = std::format("{}: {}", path, std::strerror(errno));
        return false;
    }
    v4l2_capability cap{};
    if (xioctl(fd_, VIDIOC_QUERYCAP, &cap) != 0) {
        error = path + ": not a V4L2 device";
        close();
        return false;
    }
    const uint32_t caps = cap.capabilities & V4L2_CAP_DEVICE_CAPS ? cap.device_caps : cap.capabilities;
    if (!(caps & V4L2_CAP_VIDEO_CAPTURE) || !(caps & V4L2_CAP_STREAMING)) {
        error = path + ": no streaming video capture";
        close();
        return false;
    }
    // Pick a format: an explicit one, else NV12 > YUYV > MJPEG.
    std::vector<uint32_t> offered;
    v4l2_fmtdesc desc{};
    desc.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    for (desc.index = 0; xioctl(fd_, VIDIOC_ENUM_FMT, &desc) == 0; ++desc.index) offered.push_back(desc.pixelformat);
    std::vector<uint32_t> preference = {V4L2_PIX_FMT_NV12, V4L2_PIX_FMT_YUYV, V4L2_PIX_FMT_MJPEG};
    if (auto it = query.find("format"); it != query.end()) {
        const std::string f = it->second;
        preference = {f == "nv12" ? V4L2_PIX_FMT_NV12 : f == "yuyv" ? V4L2_PIX_FMT_YUYV : V4L2_PIX_FMT_MJPEG};
    }
    uint32_t chosen = 0;
    for (uint32_t p : preference)
        if (std::find(offered.begin(), offered.end(), p) != offered.end()) { chosen = p; break; }
    if (!chosen) {
        std::string list;
        for (uint32_t f : offered) list += fourcc(f) + " ";
        error = path + ": no supported format (offers: " + list + ")";
        close();
        return false;
    }
    v4l2_format fmt{};
    fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    xioctl(fd_, VIDIOC_G_FMT, &fmt);
    fmt.fmt.pix.pixelformat = chosen;
    const bool sizeGiven = queryNumber(query, "width") >= 1 || queryNumber(query, "height") >= 1;
    const CaptureMode best = sizeGiven ? CaptureMode{} : bestMode(fd_, chosen);
    if (best.width) {
        fmt.fmt.pix.width = best.width;
        fmt.fmt.pix.height = best.height;
    }
    if (const double w = queryNumber(query, "width"); w >= 1) fmt.fmt.pix.width = uint32_t(w);
    if (const double h = queryNumber(query, "height"); h >= 1) fmt.fmt.pix.height = uint32_t(h);
    fmt.fmt.pix.field = V4L2_FIELD_NONE;
    if (xioctl(fd_, VIDIOC_S_FMT, &fmt) != 0 || fmt.fmt.pix.pixelformat != chosen) {
        error = std::format("{}: VIDIOC_S_FMT {} failed: {}", path, fourcc(chosen), std::strerror(errno));
        close();
        return false;
    }
    pixelFormat_ = chosen;
    width_ = fmt.fmt.pix.width;
    height_ = fmt.fmt.pix.height;
    bytesPerLine_ = fmt.fmt.pix.bytesperline;
    colorspace_ = int(fmt.fmt.pix.colorspace);
    quantization_ = int(fmt.fmt.pix.quantization);
    ycbcrEnc_ = int(fmt.fmt.pix.ycbcr_enc);
    xferFunc_ = int(fmt.fmt.pix.xfer_func);

    v4l2_streamparm parm{};
    parm.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    double fps = queryNumber(query, "fps");
    if (fps <= 0 && best.width && best.width == width_ && best.height == height_) fps = best.fps;
    if (fps > 0) {
        parm.parm.capture.timeperframe = {1000, uint32_t(fps * 1000)};
        xioctl(fd_, VIDIOC_S_PARM, &parm);
    }
    if (xioctl(fd_, VIDIOC_G_PARM, &parm) == 0 && parm.parm.capture.timeperframe.numerator)
        fps_ = double(parm.parm.capture.timeperframe.denominator) / parm.parm.capture.timeperframe.numerator;

    v4l2_requestbuffers req{};
    req.count = kBufferCount;
    req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    req.memory = V4L2_MEMORY_MMAP;
    if (xioctl(fd_, VIDIOC_REQBUFS, &req) != 0 || req.count < 2) {
        error = std::format("{}: VIDIOC_REQBUFS: {} (device busy?)", path, std::strerror(errno));
        close();
        return false;
    }
    buffers_.resize(req.count);
    for (uint32_t i = 0; i < req.count; ++i) {
        v4l2_buffer b{};
        b.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        b.memory = V4L2_MEMORY_MMAP;
        b.index = i;
        if (xioctl(fd_, VIDIOC_QUERYBUF, &b) != 0) {
            error = "VIDIOC_QUERYBUF failed";
            close();
            return false;
        }
        buffers_[i].length = b.length;
        buffers_[i].data = mmap(nullptr, b.length, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, b.m.offset);
        if (buffers_[i].data == MAP_FAILED || xioctl(fd_, VIDIOC_QBUF, &b) != 0) {
            error = "buffer map/queue failed";
            close();
            return false;
        }
    }
    if (pixelFormat_ == V4L2_PIX_FMT_MJPEG) {
        const AVCodec* codec = avcodec_find_decoder(AV_CODEC_ID_MJPEG);
        mjpeg_ = codec ? avcodec_alloc_context3(codec) : nullptr;
        if (!mjpeg_ || avcodec_open2(mjpeg_, codec, nullptr) < 0) {
            error = "MJPEG decoder unavailable";
            close();
            return false;
        }
        packet_ = av_packet_alloc();
    }
    if (pixelFormat_ != V4L2_PIX_FMT_MJPEG) {
        poolStride_ = int((width_ + 63) & ~63u);
        // NV12 has (height + 1) / 2 chroma rows (an odd height keeps the last row's chroma).
        pool_ = av_buffer_pool_init(size_t(poolStride_) * (height_ + (height_ + 1) / 2) + 64, nullptr);
    }
    v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    if (xioctl(fd_, VIDIOC_STREAMON, &type) != 0) {
        error = std::format("{}: VIDIOC_STREAMON: {}", path, std::strerror(errno));
        close();
        return false;
    }
    streaming_ = true;
    description_ = std::format("{} ({}) {} {}x{} {:.2f} fps", reinterpret_cast<const char*>(cap.card), path,
        fourcc(pixelFormat_), width_, height_, fps_);
    log::info(kComponent, "streaming " + description_);
    return true;
}

V4l2Capture::Result V4l2Capture::read(AVFrame*& out, double& seconds, int timeoutMs)
{
    out = nullptr;
    pollfd p{fd_, POLLIN, 0};
    const int r = poll(&p, 1, timeoutMs);
    if (r == 0) return Result::Timeout;
    if (r < 0) return errno == EINTR ? Result::Timeout : Result::Error;
    v4l2_buffer b{};
    b.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    b.memory = V4L2_MEMORY_MMAP;
    if (xioctl(fd_, VIDIOC_DQBUF, &b) != 0) {
        if (errno == EAGAIN) return Result::Timeout;
        log::error(kComponent, std::string("VIDIOC_DQBUF: ") + std::strerror(errno));
        return Result::Error;
    }
    if (b.index >= buffers_.size()) return Result::Timeout;   // not one of ours: never index it
    seconds = double(b.timestamp.tv_sec) + double(b.timestamp.tv_usec) * 1e-6;
    const auto* data = static_cast<const uint8_t*>(buffers_[b.index].data);
    // The mapping must hold a whole picture of the negotiated layout before it is read.
    const size_t rowBytes = bytesPerLine_ ? bytesPerLine_ : pixelFormat_ == V4L2_PIX_FMT_YUYV ? size_t(width_) * 2 : width_;
    const size_t needed = pixelFormat_ == V4L2_PIX_FMT_MJPEG ? 0
        : pixelFormat_ == V4L2_PIX_FMT_NV12 ? rowBytes * (height_ + (height_ + 1) / 2) : rowBytes * height_;
    if (buffers_[b.index].length < needed) {
        xioctl(fd_, VIDIOC_QBUF, &b);
        log::warn(kComponent, std::format("buffer of {} bytes is smaller than a {}x{} picture; dropped",
            buffers_[b.index].length, width_, height_));
        return Result::Timeout;
    }
    AVFrame* f = av_frame_alloc();
    bool ok = true;
    if (b.flags & V4L2_BUF_FLAG_ERROR) {
        log::warn(kComponent, "driver marked a buffer corrupt; dropped");
        ok = false;
    } else if (pixelFormat_ == V4L2_PIX_FMT_MJPEG) {
        const uint32_t used = std::min<uint32_t>(b.bytesused, uint32_t(buffers_[b.index].length));
        ok = av_new_packet(packet_, int(used)) >= 0;
        if (ok) std::memcpy(packet_->data, data, used);
        ok = ok && avcodec_send_packet(mjpeg_, packet_) >= 0 && avcodec_receive_frame(mjpeg_, f) >= 0;
        av_packet_unref(packet_);
    } else {
        // YUYV becomes NV12 here, in one pass over the driver's buffer (no copy + swscale on the
        // decode thread: that took ~2 ms of every 1080p frame's latency). Chroma rows are
        // averaged in pairs (4:2:2 -> 4:2:0, centred like a vertical half-pixel filter).
        f->format = AV_PIX_FMT_NV12;
        f->width = int(width_);
        f->height = int(height_);
        f->buf[0] = pool_ ? av_buffer_pool_get(pool_) : nullptr;
        ok = f->buf[0] != nullptr;
        if (ok) {
            f->data[0] = f->buf[0]->data;
            f->linesize[0] = poolStride_;
            f->data[1] = f->data[0] + size_t(poolStride_) * height_;
            f->linesize[1] = poolStride_;
        }
        if (ok && pixelFormat_ == V4L2_PIX_FMT_NV12) {
            const uint32_t stride = bytesPerLine_ ? bytesPerLine_ : width_;
            for (uint32_t y = 0; y < height_; ++y) std::memcpy(f->data[0] + size_t(y) * f->linesize[0], data + size_t(y) * stride, width_);
            const uint8_t* uv = data + size_t(stride) * height_;
            for (uint32_t y = 0; y < (height_ + 1) / 2; ++y) std::memcpy(f->data[1] + size_t(y) * f->linesize[1], uv + size_t(y) * stride, width_);
        } else if (ok) {
            const uint32_t stride = bytesPerLine_ ? bytesPerLine_ : width_ * 2;
            yuyvToNv12(data, stride, width_, height_, f->data[0], f->linesize[0], f->data[1], f->linesize[1]);
        }
    }
    xioctl(fd_, VIDIOC_QBUF, &b); // hand the buffer back before anything else
    if (!ok) {
        av_frame_free(&f);
        return Result::Timeout;
    }
    setColor(f, colorspace_, quantization_, ycbcrEnc_, xferFunc_, height_);
    out = f;
    return Result::Frame;
}

} // namespace veyra::lnx::media
