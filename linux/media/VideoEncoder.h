#pragma once

// libavcodec video encoder for tightly packed NV12 frames (Y plane, then the
// interleaved UV plane), shared by the file export and the live recorder.
// The first candidate that opens wins; every attempt is logged. VA-API
// encoders get the frames through a VA-API surface pool (upload by
// libavutil); software encoders take NV12 or yuv420p.

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

extern "C" {
#include <libavutil/rational.h>
}

struct AVCodecContext;
struct AVBufferRef;
struct AVFrame;
struct AVOutputFormat;
struct AVPacket;

namespace veyra::lnx::media {

struct EncoderRequest {
    std::vector<std::string> candidates;
    bool explicitChoice = false;   // the user named the encoder: no size-based skips
    uint32_t width = 0, height = 0;
    AVRational frameRate{30, 1};
    int timeBase = 90000;          // pts unit is 1/timeBase s
    int quality = -1;              // CRF / QP; -1: per-encoder default
    bool realtime = false;         // live recording: fastest presets, bitrate control
    const AVOutputFormat* container = nullptr; // checked for codec support and global headers
    std::string label = "encoder"; // log component
};

class VideoEncoder {
public:
    VideoEncoder();
    ~VideoEncoder();
    VideoEncoder(const VideoEncoder&) = delete;
    VideoEncoder& operator=(const VideoEncoder&) = delete;

    bool open(const EncoderRequest& request, std::string& error);
    void close();
    bool isOpen() const;
    AVCodecContext* context() const { return context_; }
    const std::string& name() const { return name_; }
    std::string description() const;

    using PacketSink = std::function<bool(AVPacket* packet)>; // packet in the codec time base
    // `nv12`: width*height luma bytes, then width*height/2 interleaved chroma bytes.
    // `pts` is in 1/timeBase units and must increase.
    bool encodeNv12(const uint8_t* nv12, int64_t pts, const PacketSink& sink, std::string& error);
    bool flush(const PacketSink& sink, std::string& error);

private:
    bool drain(const PacketSink& sink, std::string& error);

    AVCodecContext* context_ = nullptr;
    AVBufferRef* hwDevice_ = nullptr;
    AVBufferRef* hwFrames_ = nullptr;
    AVFrame* frame_ = nullptr;
    AVPacket* packet_ = nullptr;
    int swFormat_ = -1;
    uint32_t width_ = 0, height_ = 0;
    std::string name_, label_;
};

std::string averrorText(int code);

} // namespace veyra::lnx::media
