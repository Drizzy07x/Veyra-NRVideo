// SPDX-License-Identifier: GPL-3.0-only
#include "media/VideoEncoder.h"

#include "common/Log.h"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/hwcontext.h>
#include <libavutil/opt.h>
#include <libavutil/pixdesc.h>
}

#include <cmath>
#include <cstring>
#include <format>

namespace veyra::lnx::media {
namespace {

bool supportsPixFmt(const AVCodec* codec, AVPixelFormat format)
{
    const void* list = nullptr;
    int count = 0;
    if (avcodec_get_supported_config(nullptr, codec, AV_CODEC_CONFIG_PIX_FORMAT, 0, &list, &count) < 0 || !list) return false;
    const auto* formats = static_cast<const AVPixelFormat*>(list);
    for (int i = 0; i < count; ++i)
        if (formats[i] == format) return true;
    return false;
}

const char* pixName(int f)
{
    const char* n = av_get_pix_fmt_name(AVPixelFormat(f));
    return n ? n : "?";
}

} // namespace

std::string averrorText(int code)
{
    char buffer[AV_ERROR_MAX_STRING_SIZE]{};
    av_strerror(code, buffer, sizeof(buffer));
    return buffer;
}

VideoEncoder::VideoEncoder() = default;
VideoEncoder::~VideoEncoder() { close(); }

bool VideoEncoder::isOpen() const { return context_ && avcodec_is_open(context_); }

void VideoEncoder::close()
{
    if (context_) avcodec_free_context(&context_);
    if (hwFrames_) av_buffer_unref(&hwFrames_);
    if (hwDevice_) av_buffer_unref(&hwDevice_);
    if (frame_) av_frame_free(&frame_);
    if (packet_) av_packet_free(&packet_);
    name_.clear();
}

std::string VideoEncoder::description() const
{
    if (!isOpen()) return "none";
    return std::format("{} {}x{} {}", name_, width_, height_, hwFrames_ ? "VA-API NV12" : pixName(swFormat_));
}

bool VideoEncoder::open(const EncoderRequest& q, std::string& error)
{
    close();
    label_ = q.label;
    width_ = q.width;
    height_ = q.height;
    const double fps = av_q2d(q.frameRate) > 0 ? av_q2d(q.frameRate) : 30.0;
    for (const std::string& name : q.candidates) {
        const AVCodec* codec = avcodec_find_encoder_by_name(name.c_str());
        if (!codec) {
            log::info(label_.c_str(), name + ": not in this FFmpeg");
            continue;
        }
        if (q.container && avformat_query_codec(q.container, codec->id, FF_COMPLIANCE_NORMAL) != 1) {
            log::info(label_.c_str(), std::format("{}: not accepted by the {} container", name, q.container->name));
            continue;
        }
        // Measured with Mesa 26 / RADV NAVI32: av1_vaapi at 1920x1080 writes a
        // 1920x1082 stream (two extra rows in every decoder). Sizes that are
        // multiples of 16 come out exact, so automatic choice only uses it there.
        if (name == "av1_vaapi" && (q.width % 16 || q.height % 16)) {
            if (!q.explicitChoice) {
                log::info(label_.c_str(), std::format("av1_vaapi: skipped for {}x{} (not a multiple of 16)", q.width, q.height));
                continue;
            }
            log::warn(label_.c_str(), std::format("av1_vaapi at {}x{}: some drivers code extra rows at this size", q.width, q.height));
        }
        AVCodecContext* c = avcodec_alloc_context3(codec);
        c->width = int(q.width);
        c->height = int(q.height);
        c->time_base = {1, q.timeBase};
        c->framerate = q.frameRate;
        c->sample_aspect_ratio = {1, 1};
        c->color_range = AVCOL_RANGE_MPEG;
        c->colorspace = AVCOL_SPC_BT709;
        c->color_trc = AVCOL_TRC_BT709;
        c->color_primaries = AVCOL_PRI_BT709;
        c->gop_size = std::max(1, int(std::lround(fps * (q.realtime ? 2 : 4))));
        c->thread_count = 0;
        if (q.container && (q.container->flags & AVFMT_GLOBALHEADER)) c->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
        const bool vaapi = name.find("_vaapi") != std::string::npos;
        if (vaapi) {
            AVBufferRef* device = nullptr;
            if (av_hwdevice_ctx_create(&device, AV_HWDEVICE_TYPE_VAAPI, nullptr, nullptr, 0) < 0) {
                log::info(label_.c_str(), name + ": no VA-API device");
                avcodec_free_context(&c);
                continue;
            }
            AVBufferRef* frames = av_hwframe_ctx_alloc(device);
            auto* fc = reinterpret_cast<AVHWFramesContext*>(frames->data);
            fc->format = AV_PIX_FMT_VAAPI;
            fc->sw_format = AV_PIX_FMT_NV12;
            fc->width = int(q.width);
            fc->height = int(q.height);
            fc->initial_pool_size = 8;
            if (av_hwframe_ctx_init(frames) < 0) {
                av_buffer_unref(&frames);
                av_buffer_unref(&device);
                avcodec_free_context(&c);
                log::info(label_.c_str(), name + ": VA-API frame pool failed");
                continue;
            }
            c->pix_fmt = AV_PIX_FMT_VAAPI;
            c->hw_frames_ctx = av_buffer_ref(frames);
            av_opt_set(c->priv_data, "rc_mode", "CQP", 0);
            const int defaultQp = name == "av1_vaapi" ? 100 : name == "hevc_vaapi" ? 25 : 23;
            c->global_quality = q.quality >= 0 ? q.quality : defaultQp;
            if (q.realtime) c->max_b_frames = 0;
            hwDevice_ = device;
            hwFrames_ = frames;
            swFormat_ = AV_PIX_FMT_NV12;
        } else {
            swFormat_ = supportsPixFmt(codec, AV_PIX_FMT_NV12) ? AV_PIX_FMT_NV12
                      : supportsPixFmt(codec, AV_PIX_FMT_YUV420P) ? AV_PIX_FMT_YUV420P : AV_PIX_FMT_NONE;
            if (swFormat_ == AV_PIX_FMT_NONE) {
                log::info(label_.c_str(), name + ": takes neither NV12 nor yuv420p");
                avcodec_free_context(&c);
                continue;
            }
            c->pix_fmt = AVPixelFormat(swFormat_);
            if (name == "libsvtav1") {
                av_opt_set_int(c->priv_data, "crf", q.quality >= 0 ? q.quality : 30, 0);
                av_opt_set_int(c->priv_data, "preset", q.realtime ? 11 : 8, 0);
            } else if (name == "libvpx-vp9") {
                av_opt_set_int(c->priv_data, "crf", q.quality >= 0 ? q.quality : 31, 0);
                c->bit_rate = 0;
                av_opt_set_int(c->priv_data, "row-mt", 1, 0);
                av_opt_set_int(c->priv_data, "cpu-used", q.realtime ? 8 : 4, 0);
                if (q.realtime) av_opt_set(c->priv_data, "deadline", "realtime", 0);
            } else if (name == "libopenh264") {
                // Bitrate rate control: ~0.1 bit per pixel per frame.
                c->bit_rate = int64_t(double(q.width) * q.height * fps * 0.1);
            } else if (name == "libx264") {
                av_opt_set_int(c->priv_data, "crf", q.quality >= 0 ? q.quality : 21, 0);
                av_opt_set(c->priv_data, "preset", q.realtime ? "veryfast" : "medium", 0);
            }
        }
        const int r = avcodec_open2(c, codec, nullptr);
        if (r < 0) {
            log::info(label_.c_str(), std::format("{}: open failed ({})", name, averrorText(r)));
            avcodec_free_context(&c);
            if (hwFrames_) av_buffer_unref(&hwFrames_);
            if (hwDevice_) av_buffer_unref(&hwDevice_);
            continue;
        }
        context_ = c;
        name_ = name;
        frame_ = av_frame_alloc();
        packet_ = av_packet_alloc();
        log::info(label_.c_str(), std::format("encoder {} {:.3f} fps", description(), fps));
        return true;
    }
    std::string tried;
    for (const auto& c : q.candidates) tried += (tried.empty() ? "" : ", ") + c;
    error = "no usable encoder (tried: " + tried + ")";
    return false;
}

bool VideoEncoder::drain(const PacketSink& sink, std::string& error)
{
    for (;;) {
        const int r = avcodec_receive_packet(context_, packet_);
        if (r == AVERROR(EAGAIN) || r == AVERROR_EOF) return true;
        if (r < 0) {
            error = "encode: " + averrorText(r);
            return false;
        }
        const bool ok = sink(packet_);
        av_packet_unref(packet_);
        if (!ok) {
            if (error.empty()) error = "packet write failed";
            return false;
        }
    }
}

bool VideoEncoder::encodeNv12(const uint8_t* data, int64_t pts, const PacketSink& sink, std::string& error)
{
    if (!isOpen()) {
        error = "encoder not open";
        return false;
    }
    const uint32_t w = width_, h = height_;
    const size_t lumaBytes = size_t(w) * h;
    av_frame_unref(frame_);
    frame_->format = swFormat_;
    frame_->width = int(w);
    frame_->height = int(h);
    if (av_frame_get_buffer(frame_, 0) < 0) {
        error = "frame buffer";
        return false;
    }
    for (uint32_t y = 0; y < h; ++y) std::memcpy(frame_->data[0] + size_t(y) * frame_->linesize[0], data + size_t(y) * w, w);
    const uint8_t* uv = data + lumaBytes;
    if (swFormat_ == AV_PIX_FMT_NV12) {
        for (uint32_t y = 0; y < h / 2; ++y)
            std::memcpy(frame_->data[1] + size_t(y) * frame_->linesize[1], uv + size_t(y) * w, w);
    } else { // yuv420p: de-interleave
        for (uint32_t y = 0; y < h / 2; ++y) {
            const uint8_t* row = uv + size_t(y) * w;
            uint8_t* u = frame_->data[1] + size_t(y) * frame_->linesize[1];
            uint8_t* v = frame_->data[2] + size_t(y) * frame_->linesize[2];
            for (uint32_t x = 0; x < w / 2; ++x) {
                u[x] = row[2 * x];
                v[x] = row[2 * x + 1];
            }
        }
    }
    frame_->color_range = AVCOL_RANGE_MPEG;
    frame_->colorspace = AVCOL_SPC_BT709;
    frame_->color_trc = AVCOL_TRC_BT709;
    frame_->color_primaries = AVCOL_PRI_BT709;
    AVFrame* send = frame_;
    AVFrame* hw = nullptr;
    if (hwFrames_) {
        hw = av_frame_alloc();
        if (av_hwframe_get_buffer(hwFrames_, hw, 0) < 0 || av_hwframe_transfer_data(hw, frame_, 0) < 0) {
            av_frame_free(&hw);
            error = "VA-API upload failed";
            return false;
        }
        av_frame_copy_props(hw, frame_);
        send = hw;
    }
    send->pts = pts;
    const int r = avcodec_send_frame(context_, send);
    if (hw) av_frame_free(&hw);
    if (r < 0) {
        error = "send frame: " + averrorText(r);
        return false;
    }
    return drain(sink, error);
}

bool VideoEncoder::flush(const PacketSink& sink, std::string& error)
{
    if (!isOpen()) return true;
    avcodec_send_frame(context_, nullptr);
    return drain(sink, error);
}

} // namespace veyra::lnx::media
