#include "media/VideoDecoder.h"
#include "media/V4l2Capture.h"

#include <chrono>
#include <cstring>
#include <cstdlib>
#include <string_view>
#include <thread>

#include "common/Log.h"
#include "veyra/pipeline/ColorMetadata.h"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/imgutils.h>
#include <libavutil/hwcontext.h>
#include <libavutil/pixdesc.h>
#include <libswscale/swscale.h>
}

#include <algorithm>
#include <cmath>
#include <format>
#include <thread>

namespace veyra::lnx::media {
namespace {

constexpr const char* kComponent = "decode";

std::string avError(int code)
{
    char buffer[AV_ERROR_MAX_STRING_SIZE]{};
    av_strerror(code, buffer, sizeof(buffer));
    return std::format("{} ({})", buffer, code);
}

// Layouts YuvIngest uploads without conversion.
bool directFormat(int format)
{
    switch (format) {
    case AV_PIX_FMT_NV12: case AV_PIX_FMT_P010LE: case AV_PIX_FMT_P016LE:
    case AV_PIX_FMT_YUV420P: case AV_PIX_FMT_YUVJ420P:
    case AV_PIX_FMT_YUV420P10LE: case AV_PIX_FMT_YUV420P12LE:
        return true;
    default:
        return false;
    }
}

// Same stream-level seeding the Windows MediaFileSource does before the
// per-frame resolveFrameColor pass.
pipeline::ColorDescription streamColor(const AVCodecParameters* p)
{
    using namespace pipeline;
    ColorDescription cd{};
    switch (p->color_range) {
    case AVCOL_RANGE_JPEG: cd.range = ColorRange::Full; break;
    case AVCOL_RANGE_MPEG: cd.range = ColorRange::Limited; break;
    default: break;
    }
    switch (p->color_space) {
    case AVCOL_SPC_BT470BG: case AVCOL_SPC_SMPTE170M: cd.matrix = YuvMatrix::BT601; break;
    case AVCOL_SPC_BT709: cd.matrix = YuvMatrix::BT709; break;
    case AVCOL_SPC_BT2020_NCL: cd.matrix = YuvMatrix::BT2020NCL; break;
    case AVCOL_SPC_BT2020_CL: cd.matrix = YuvMatrix::BT2020CL; break;
    default: break;
    }
    switch (p->color_trc) {
    case AVCOL_TRC_SMPTE2084: cd.transfer = TransferFunction::PQ; break;
    case AVCOL_TRC_ARIB_STD_B67: cd.transfer = TransferFunction::HLG; break;
    case AVCOL_TRC_BT709: case AVCOL_TRC_SMPTE170M: cd.transfer = TransferFunction::BT709; break;
    case AVCOL_TRC_IEC61966_2_1: cd.transfer = TransferFunction::SRGB; break;
    case AVCOL_TRC_BT2020_10: cd.transfer = TransferFunction::BT2020_10; break;
    case AVCOL_TRC_LINEAR: cd.transfer = TransferFunction::Linear; break;
    default: break;
    }
    switch (p->color_primaries) {
    case AVCOL_PRI_BT470M: case AVCOL_PRI_BT470BG: cd.primaries = ColorPrimaries::BT601_625; break;
    case AVCOL_PRI_SMPTE170M: cd.primaries = ColorPrimaries::BT601_525; break;
    case AVCOL_PRI_BT709: cd.primaries = ColorPrimaries::BT709; break;
    case AVCOL_PRI_BT2020: cd.primaries = ColorPrimaries::BT2020; break;
    default: break;
    }
    if (cd.primaries == ColorPrimaries::Unknown) {
        cd.primaries = cd.matrix == YuvMatrix::BT2020NCL || cd.matrix == YuvMatrix::BT2020CL ? ColorPrimaries::BT2020 : ColorPrimaries::BT709;
        cd.primariesAssumed = true;
    }
    // Desktop SDR playback keeps RGB signal levels (see ColorMetadata.h
    // workingTransferCode); identical to MediaFileSource on Windows.
    cd.preserveSdrCodeValues = true;
    if (const auto* d = av_packet_side_data_get(p->coded_side_data, p->nb_coded_side_data, AV_PKT_DATA_MASTERING_DISPLAY_METADATA);
        d && d->size >= sizeof(AVMasteringDisplayMetadata)) {
        const auto* m = reinterpret_cast<const AVMasteringDisplayMetadata*>(d->data);
        if (m->has_luminance && m->max_luminance.den > 0) cd.hdrMasteringPeakNits = float(av_q2d(m->max_luminance));
    }
    if (const auto* d = av_packet_side_data_get(p->coded_side_data, p->nb_coded_side_data, AV_PKT_DATA_CONTENT_LIGHT_LEVEL);
        d && d->size >= sizeof(AVContentLightMetadata)) {
        const auto* m = reinterpret_cast<const AVContentLightMetadata*>(d->data);
        cd.hdrMaxCllNits = float(m->MaxCLL);
        cd.hdrMaxFallNits = float(m->MaxFALL);
    }
    return cd;
}

// get_format for VA-API: take the hardware surface when offered, otherwise
// let FFmpeg fall back to its software output (the decoder still works).
AVPixelFormat pickVaapi(AVCodecContext*, const AVPixelFormat* formats)
{
    for (const AVPixelFormat* f = formats; *f != AV_PIX_FMT_NONE; ++f)
        if (*f == AV_PIX_FMT_VAAPI) return *f;
    log::warn("decode", "VA-API surface not offered for this stream; software decode");
    return formats[0];
}

} // namespace

void AVFrameDeleter::operator()(AVFrame* f) const { av_frame_free(&f); }

bool isCaptureDevice(const std::string& path)
{
    return path.rfind("/dev/video", 0) == 0 || path.rfind("v4l2://", 0) == 0;
}

VideoDecoder::VideoDecoder() = default;
VideoDecoder::~VideoDecoder() { close(); }

bool VideoDecoder::open(const std::string& path, std::string& error)
{
    close();
    if (isCaptureDevice(path)) {
        capture_ = std::make_unique<V4l2Capture>();
        if (!capture_->open(path, error)) {
            capture_.reset();
            return false;
        }
        info_ = {};
        info_.width = capture_->width();
        info_.height = capture_->height();
        info_.fps = capture_->fps();
        info_.codec = "v4l2";
        info_.pixelFormat = capture_->description();
        info_.live = true;
        capturePath_ = path;
        silentPeriods_ = 0;
        captureDown_ = false;
        reopenFailures_ = 0;
        deviceErrors_ = 0;
        freshFrames_ = 120;   // the first stream: no signal yet is normal, not a stall
        streamColor_ = {};
        streamColor_.preserveSdrCodeValues = true; // like MediaFileSource for desktop SDR
        captureEpoch_ = -1;
        const char* dedup = std::getenv("VEYRA_CAPTURE_DEDUP");
        dropRepeats_ = !(dedup && std::string_view(dedup) == "0");
        kept_.clear();
        keptSeconds_ = repeatsLogged_ = -1;
        repeatsSkipped_ = picturesKept_ = 0;
        return true;
    }
    int r = avformat_open_input(&format_, path.c_str(), nullptr, nullptr);
    if (r < 0) {
        error = "open: " + avError(r);
        return false;
    }
    r = avformat_find_stream_info(format_, nullptr);
    if (r < 0) {
        error = "stream info: " + avError(r);
        close();
        return false;
    }
    const AVCodec* codec = nullptr;
    streamIndex_ = av_find_best_stream(format_, AVMEDIA_TYPE_VIDEO, -1, -1, &codec, 0);
    if (streamIndex_ < 0 || !codec) {
        error = "no decodable video stream";
        close();
        return false;
    }
    AVStream* stream = format_->streams[streamIndex_];
    softwareDecoder_ = codec;
    hwFailures_ = 0;
    // Hardware decode (VA-API): FFmpeg's best decoder for a codec may be a
    // software-only library (libdav1d for AV1), so look for any decoder of the
    // same codec with a VA-API config, and use it only once a VA-API device
    // opens; otherwise keep the software decoder. Frames come back as
    // NV12/P010 through one GPU -> CPU copy into the same upload path as
    // software decode. VEYRA_HWDEC=0 disables it.
    info_ = {};
    AVBufferRef* hwDevice = nullptr;
    const char* hwdec = std::getenv("VEYRA_HWDEC");
    if (!(hwdec && std::string_view(hwdec) == "0")) {
        auto hasVaapi = [](const AVCodec* c) {
            for (int i = 0;; ++i) {
                const AVCodecHWConfig* config = avcodec_get_hw_config(c, i);
                if (!config) return false;
                if (config->device_type == AV_HWDEVICE_TYPE_VAAPI && (config->methods & AV_CODEC_HW_CONFIG_METHOD_HW_DEVICE_CTX))
                    return true;
            }
        };
        const AVCodec* hwCodec = hasVaapi(codec) ? codec : nullptr;
        void* it = nullptr;
        for (const AVCodec* c; !hwCodec && (c = av_codec_iterate(&it));)
            if (av_codec_is_decoder(c) && c->id == codec->id && hasVaapi(c)) hwCodec = c;
        if (hwCodec && av_hwdevice_ctx_create(&hwDevice, AV_HWDEVICE_TYPE_VAAPI, nullptr, nullptr, 0) == 0) {
            codec = hwCodec;
            info_.hwaccel = "vaapi";
        } else if (hwCodec) {
            log::info(kComponent, "VA-API device unavailable; software decode");
        }
    }
    codec_ = avcodec_alloc_context3(codec);
    avcodec_parameters_to_context(codec_, stream->codecpar);
    codec_->thread_count = std::clamp(int(std::thread::hardware_concurrency()), 1, 16);
    codec_->thread_type = FF_THREAD_FRAME | FF_THREAD_SLICE;
    if (hwDevice) {
        hwDevice_ = av_buffer_ref(hwDevice);
        codec_->hw_device_ctx = hwDevice; // owned by the codec context
        codec_->get_format = pickVaapi;
    }
    decoder_ = codec;
    r = avcodec_open2(codec_, codec, nullptr);
    if (r < 0) {
        error = "codec open: " + avError(r);
        close();
        return false;
    }
    packet_ = av_packet_alloc();
    timeBase_ = av_q2d(stream->time_base);
    startOffset_ = !capture_ && format_->start_time != AV_NOPTS_VALUE ? double(format_->start_time) / AV_TIME_BASE : 0.0;
    streamColor_ = streamColor(stream->codecpar);
    const AVRational rate = av_guess_frame_rate(format_, stream, nullptr);
    info_.width = uint32_t(codec_->width);
    info_.height = uint32_t(codec_->height);
    info_.fps = rate.num > 0 && rate.den > 0 ? av_q2d(rate) : 0;
    info_.durationSeconds = format_->duration > 0 ? double(format_->duration) / AV_TIME_BASE : 0;
    info_.codec = codec->name;
    const char* pix = av_get_pix_fmt_name(codec_->pix_fmt);
    info_.pixelFormat = pix ? pix : "?";
    log::info(kComponent, std::format("opened {} codec={} {}x{} fmt={} fps={:.3f} duration={:.1f}s threads={} hwaccel={}", path,
        info_.codec, info_.width, info_.height, info_.pixelFormat, info_.fps, info_.durationSeconds, codec_->thread_count,
        info_.hwaccel.empty() ? "none" : info_.hwaccel));
    return true;
}

void VideoDecoder::close()
{
    capture_.reset();
    if (sws_) sws_freeContext(sws_);
    sws_ = nullptr;
    if (packet_) av_packet_free(&packet_);
    if (codec_) avcodec_free_context(&codec_);
    if (hwDevice_) av_buffer_unref(&hwDevice_);
    decoder_ = nullptr;
    if (format_) avformat_close_input(&format_);
    streamIndex_ = -1;
    havePts_ = false;
    draining_ = false;
    frameIndex_ = 0;
}

bool VideoDecoder::isRepeat(const AVFrame* frame, double seconds)
{
    if (!dropRepeats_ || !frame->data[0]) return false;
    // The first plane holds the whole picture (YUYV) or its luma (NV12, decoded MJPEG).
    const int rowBytes = frame->format == AV_PIX_FMT_YUYV422 ? frame->width * 2 : frame->width;
    const int rows = frame->height;
    const size_t size = size_t(rowBytes) * size_t(rows);
    const bool comparable = kept_.size() == size && keptWidth_ == frame->width && keptHeight_ == frame->height &&
        keptFormat_ == frame->format && keptSeconds_ >= 0 && seconds > keptSeconds_;
    // Capture noise on a repeated picture is at most +-2 per component (UltraSemi YUYV, 30 fps
    // PS5 games: repeats never above 2). A real picture can change very little: a nearly still
    // scene with a small or slow animation changed only 7 components by more than 3 (max 4),
    // but always 397 or more by more than 2. So a repeat has at most 16 components off by more
    // than 2; a noisier card keeps every picture (safe: nothing is lost). A repeat older than 60 ms is kept: stills keep refreshing at ~16 fps, and a
    // 15-24 fps game never waits that long between pictures.
    if (comparable && seconds - keptSeconds_ < 0.060) {
        constexpr size_t limit = 16;
        size_t over = 0;
        for (int y = 0; y < rows && over <= limit; ++y) {
            const uint8_t* a = frame->data[0] + size_t(y) * size_t(frame->linesize[0]);
            const uint8_t* b = kept_.data() + size_t(y) * size_t(rowBytes);
            uint32_t rowOver = 0;
            for (int x = 0; x < rowBytes; ++x) {
                const int d = int(a[x]) - int(b[x]);
                rowOver += uint32_t(d > 2 || d < -2);
            }
            over += rowOver;
        }
        if (over <= limit) {
            ++repeatsSkipped_;
            return true;
        }
    }
    kept_.resize(size);
    for (int y = 0; y < rows; ++y)
        std::memcpy(kept_.data() + size_t(y) * size_t(rowBytes), frame->data[0] + size_t(y) * size_t(frame->linesize[0]), size_t(rowBytes));
    keptWidth_ = frame->width;
    keptHeight_ = frame->height;
    keptFormat_ = frame->format;
    keptSeconds_ = seconds;
    ++picturesKept_;
    // Every 10 s while repeats are dropped: the content rate behind the capture rate.
    if (repeatsLogged_ < 0) repeatsLogged_ = seconds;
    if (seconds - repeatsLogged_ >= 10.0) {
        if (repeatsSkipped_)
            log::info(kComponent, std::format("capture: content {:.1f} fps, {} repeated pictures skipped",
                double(picturesKept_) / (seconds - repeatsLogged_), repeatsSkipped_));
        repeatsLogged_ = seconds;
        repeatsSkipped_ = picturesKept_ = 0;
    }
    return false;
}

void VideoDecoder::reopenCapture()
{
    std::string error;
    const bool wasDown = captureDown_;
    captureDown_ = !capture_->open(capturePath_, error);
    freshFrames_ = 0;
    keptSeconds_ = -1;   // the next picture starts a new comparison
    if (captureDown_) {
        // Logged once per outage (and every ~30 s), not at every retry.
        if (!wasDown || ++reopenFailures_ % 60 == 0) log::warn(kComponent, "capture: reopen failed: " + error);
    } else {
        if (wasDown) log::info(kComponent, "capture: device back");
        reopenFailures_ = 0;
    }
}

VideoDecoder::Result VideoDecoder::next(DecodedFrame& out)
{
    if (capture_) {
        if (captureDown_) {
            // The device went away (a reset or re-plug: the node comes back within a few
            // seconds) or would not start: try again twice a second instead of every 6 s.
            std::this_thread::sleep_for(std::chrono::milliseconds(400));
            reopenCapture();
            return Result::Error;
        }
        bool deviceError = false;
        // A card just reset often sends a frame or two and then nothing until streaming
        // restarts: while the stream is fresh, 0.6 s of silence restarts it.
        const bool fresh = freshFrames_ > 0 && freshFrames_ < 120;   // not before the first frame (no signal)
        for (int attempt = 0; attempt < (fresh ? 3 : 10);) {
            AVFrame* raw = nullptr;
            double seconds = 0;
            const auto r = capture_->read(raw, seconds, 200);
            if (r == V4l2Capture::Result::Error) {
                deviceError = true;
                break;
            }
            if (r == V4l2Capture::Result::Timeout) { ++attempt; continue; } // no signal yet / dropped buffer
            FramePtr frame(raw);
            if (isRepeat(frame.get(), seconds)) continue;   // not silence: the picture arrived before
            out.dequeued = std::chrono::steady_clock::now();
            if (captureEpoch_ < 0) captureEpoch_ = seconds;
            // Capture timestamps relative to the first frame; never fabricated.
            frame->best_effort_timestamp = AV_NOPTS_VALUE;
            if (!normalize(frame.get(), out)) return Result::Error;
            out.ptsSeconds = seconds - captureEpoch_;
            // V4L2 timestamps are CLOCK_MONOTONIC, the clock steady_clock reads on Linux.
            out.captured = std::chrono::steady_clock::time_point(
                std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(seconds)));
            out.ptsKnown = true;
            if (silentPeriods_ > 0) log::info(kComponent, "capture: frames again");
            silentPeriods_ = 0;
            deviceErrors_ = 0;
            if (freshFrames_ < 120) ++freshFrames_;
            return Result::Frame;
        }
        if (fresh && !deviceError && silentPeriods_ == 0) {
            log::info(kComponent, "capture: stream stopped right after starting; restarting it");
            reopenCapture();
            return Result::Error;
        }
        if (!deviceError) {
            ++silentPeriods_;
            if (silentPeriods_ == 1 || silentPeriods_ % 30 == 0)
                log::warn(kComponent, std::format("capture: no frame for {} s (no signal?)", silentPeriods_ * 2));
        } else if (silentPeriods_ == 0) {
            silentPeriods_ = 1;
        }
        // Some capture cards keep a stream silent after the source sleeps and wakes (a console
        // leaving rest mode) or stop sending without an error: restart streaming after 2 s of
        // silence, then every 6 s while nothing arrives; at once on a device error. A card that
        // hangs fails the restart (a UVC timeout), which the watchdog answers with a USB reset.
        if (deviceError || silentPeriods_ == 1 || silentPeriods_ % 3 == 0) {
            if (deviceError && ++deviceErrors_ > 3) {
                // A stream that starts and then fails every read: restart it every 0.5 s,
                // not ten times a second, and log it now and then.
                std::this_thread::sleep_for(std::chrono::milliseconds(500));
                if (deviceErrors_ % 20 == 0) log::warn(kComponent, std::format("capture: {} read errors in a row", deviceErrors_));
            } else {
                log::info(kComponent, "capture: restarting the stream");
            }
            reopenCapture();
        }
        return Result::Error;
    }
    if (!codec_) return Result::Error;
    FramePtr decoded(av_frame_alloc());
    for (;;) {
        int r = avcodec_receive_frame(codec_, decoded.get());
        if (r == 0) {
            if (decoded->format == AV_PIX_FMT_VAAPI) {
                // Surface -> NV12/P010 system memory (the decoder's sw_format).
                FramePtr sw(av_frame_alloc());
                const int t = av_hwframe_transfer_data(sw.get(), decoded.get(), 0);
                if (t < 0) {
                    log::error(kComponent, "VA-API frame download: " + avError(t));
                    return Result::Error;
                }
                av_frame_copy_props(sw.get(), decoded.get());
                // Surfaces are allocated at the coded (aligned) size; apply the
                // stream's crop like the software decoder output.
                sw->crop_top = decoded->crop_top;
                sw->crop_bottom = decoded->crop_bottom;
                sw->crop_left = decoded->crop_left;
                sw->crop_right = decoded->crop_right;
                if (sw->height > codec_->height && codec_->height > 0)
                    sw->crop_bottom = std::max<size_t>(sw->crop_bottom, size_t(sw->height - codec_->height));
                if (sw->width > codec_->width && codec_->width > 0)
                    sw->crop_right = std::max<size_t>(sw->crop_right, size_t(sw->width - codec_->width));
                av_frame_apply_cropping(sw.get(), AV_FRAME_CROP_UNALIGNED);
                return normalize(sw.get(), out) ? Result::Frame : Result::Error;
            }
            return normalize(decoded.get(), out) ? Result::Frame : Result::Error;
        }
        if (r == AVERROR_EOF) return Result::End;
        if (r != AVERROR(EAGAIN)) {
            log::error(kComponent, "receive_frame: " + avError(r));
            return Result::Error;
        }
        if (draining_) return Result::End;
        // Need input.
        for (;;) {
            r = av_read_frame(format_, packet_);
            if (r == AVERROR_EOF) {
                avcodec_send_packet(codec_, nullptr);
                draining_ = true;
                break;
            }
            if (r < 0) {
                log::error(kComponent, "read_frame: " + avError(r));
                return Result::Error;
            }
            if (packet_->stream_index != streamIndex_) {
                av_packet_unref(packet_);
                continue;
            }
            r = avcodec_send_packet(codec_, packet_);
            av_packet_unref(packet_);
            if (r < 0 && r != AVERROR(EAGAIN)) {
                // Corrupt packet: keep going like the Windows decoder (logged, not fatal).
                log::warn(kComponent, "send_packet: " + avError(r));
                // A decoder chosen only for VA-API (FFmpeg's native AV1) cannot decode at all when
                // the GPU lacks that codec: back to FFmpeg's own decoder from the start.
                if (frameIndex_ == 0 && decoder_ != softwareDecoder_ && softwareDecoder_ && ++hwFailures_ >= 8) {
                    log::warn(kComponent, std::format("VA-API {} decode failed; software decode with {}",
                        decoder_->name, softwareDecoder_->name));
                    decoder_ = softwareDecoder_;
                    av_buffer_unref(&hwDevice_);
                    info_.hwaccel.clear();
                    if (!reopenCodec()) return Result::Error;
                    av_seek_frame(format_, streamIndex_, 0, AVSEEK_FLAG_BACKWARD);
                    havePts_ = false;
                }
            }
            break;
        }
    }
}

bool VideoDecoder::normalize(AVFrame* decoded, DecodedFrame& out)
{
    out.color = pipeline::resolveFrameColor(*decoded, streamColor_);
    const int64_t ts = decoded->best_effort_timestamp;
    const double step = info_.fps > 0 ? 1.0 / info_.fps : 1.0 / 30.0;
    if (ts != AV_NOPTS_VALUE) {
        out.ptsSeconds = double(ts) * timeBase_ - startOffset_;
        out.ptsKnown = true;
    } else {
        out.ptsSeconds = havePts_ ? lastPts_ + step : 0;
        out.ptsKnown = false;
    }
    lastPts_ = out.ptsSeconds;
    havePts_ = true;
    out.index = frameIndex_++;

    if (directFormat(decoded->format)) {
        out.frame.reset(av_frame_clone(decoded));
        return out.frame != nullptr;
    }
    // Convert to the nearest uploadable layout, keeping bit depth class.
    const AVPixFmtDescriptor* d = av_pix_fmt_desc_get(AVPixelFormat(decoded->format));
    const bool deep = d && d->comp[0].depth > 8;
    const AVPixelFormat target = deep ? AV_PIX_FMT_P010LE : AV_PIX_FMT_NV12;
    sws_ = sws_getCachedContext(sws_, decoded->width, decoded->height, AVPixelFormat(decoded->format),
        decoded->width, decoded->height, target, SWS_BILINEAR, nullptr, nullptr, nullptr);
    if (!sws_) {
        log::error(kComponent, std::format("no swscale path from {}", d ? d->name : "?"));
        return false;
    }
    {
        // Keep the levels: a full-range source (yuvj422p from MJPEG) would otherwise be squeezed
        // to limited range while out.color still says full (washed-out picture).
        int* srcTable = nullptr;
        int* dstTable = nullptr;
        int srcRange = 0, dstRange = 0, brightness = 0, contrast = 0, saturation = 0;
        if (sws_getColorspaceDetails(sws_, &srcTable, &srcRange, &dstTable, &dstRange, &brightness, &contrast, &saturation) >= 0 &&
            dstRange != srcRange)
            sws_setColorspaceDetails(sws_, srcTable, srcRange, dstTable, srcRange, brightness, contrast, saturation);
    }
    FramePtr converted(av_frame_alloc());
    converted->format = target;
    converted->width = decoded->width;
    converted->height = decoded->height;
    if (av_frame_get_buffer(converted.get(), 64) < 0) return false;
    av_frame_copy_props(converted.get(), decoded);
    sws_scale(sws_, decoded->data, decoded->linesize, 0, decoded->height, converted->data, converted->linesize);
    if (frameIndex_ == 1)
        log::info(kComponent, std::format("swscale {} -> {} (no direct upload layout)", d ? d->name : "?",
            av_get_pix_fmt_name(target)));
    // swscale keeps the source matrix/range; the converted frame still uses
    // the colour description resolved from the decoded frame.
    out.frame = std::move(converted);
    return true;
}

bool VideoDecoder::seek(double seconds)
{
    if (capture_ || !format_) return false;
    const int64_t target = int64_t((seconds + startOffset_) / timeBase_);
    const int r = av_seek_frame(format_, streamIndex_, target, AVSEEK_FLAG_BACKWARD);
    if (r < 0) {
        log::warn(kComponent, "seek: " + avError(r));
        return false;
    }
    // After end of stream some decoders do not recover through a flush
    // (measured: FFmpeg 8 libopenh264 rejects every packet up to the next IDR
    // after a loop seek), so a drained decoder gets a fresh context.
    if (!draining_ || !reopenCodec()) avcodec_flush_buffers(codec_);
    draining_ = false;
    havePts_ = false;
    return true;
}

bool VideoDecoder::reopenCodec()
{
    if (!decoder_ || !format_ || streamIndex_ < 0) return false;
    AVCodecContext* fresh = avcodec_alloc_context3(decoder_);
    avcodec_parameters_to_context(fresh, format_->streams[streamIndex_]->codecpar);
    fresh->thread_count = codec_->thread_count;
    fresh->thread_type = codec_->thread_type;
    if (hwDevice_) {
        fresh->hw_device_ctx = av_buffer_ref(hwDevice_);
        fresh->get_format = pickVaapi;
    }
    const int r = avcodec_open2(fresh, decoder_, nullptr);
    if (r < 0) {
        log::warn(kComponent, "decoder re-open after end of stream: " + avError(r));
        avcodec_free_context(&fresh);
        return false;
    }
    avcodec_free_context(&codec_);
    codec_ = fresh;
    return true;
}

} // namespace veyra::lnx::media
