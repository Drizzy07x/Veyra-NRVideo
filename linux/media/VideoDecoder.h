#pragma once

// FFmpeg demux + decode for the Linux player. Output frames are always in one
// of the layouts YuvIngest uploads directly (NV12, P010/P016, planar 4:2:0
// 8/10/12-bit); anything else goes through swscale to NV12 or P010 so the GPU
// pass sees the same plane contract as the Windows NV12/P010 ingress.
//
// Colour metadata is resolved with the shared veyra::pipeline helpers, seeded
// like the Windows MediaFileSource (desktop SDR keeps code values).

#include "veyra/pipeline/FrameDescription.h"

#include <cstdint>
#include <memory>
#include <chrono>
#include <string>
#include <vector>

struct AVBufferRef;
struct AVCodec;
struct AVCodecContext;
struct AVFormatContext;
struct AVFrame;
struct AVPacket;
struct SwsContext;

namespace veyra::lnx::media {

struct AVFrameDeleter { void operator()(AVFrame* f) const; };
using FramePtr = std::unique_ptr<AVFrame, AVFrameDeleter>;

struct DecodedFrame {
    FramePtr frame;
    double ptsSeconds = 0;   // NaN-free: frames without PTS get the previous + 1/fps
    bool ptsKnown = false;
    uint64_t index = 0;
    pipeline::ColorDescription color;
    bool discontinuity = false; // first frame after a loop wrap: the player re-anchors its clock
    std::chrono::steady_clock::time_point arrival{}; // when the decode thread queued it (live sources)
    std::chrono::steady_clock::time_point dequeued{}; // capture devices: when the driver handed the buffer over
    std::chrono::steady_clock::time_point captured{}; // capture devices: the driver's buffer timestamp (monotonic)
};

struct StreamInfo {
    uint32_t width = 0, height = 0;
    double fps = 0;
    double durationSeconds = 0;
    std::string codec;
    std::string pixelFormat;
    std::string hwaccel; // empty: software decode
    bool live = false;   // capture device: no seek, no duration, show newest frame
};

class V4l2Capture;

// True for capture-device inputs (/dev/videoN, v4l2://...).
bool isCaptureDevice(const std::string& path);

class VideoDecoder {
public:
    enum class Result { Frame, End, Error };

    VideoDecoder();
    ~VideoDecoder();
    VideoDecoder(const VideoDecoder&) = delete;
    VideoDecoder& operator=(const VideoDecoder&) = delete;

    bool open(const std::string& path, std::string& error);
    void close();
    Result next(DecodedFrame& out);
    bool seek(double seconds);
    const StreamInfo& info() const { return info_; }

private:
    bool normalize(AVFrame* decoded, DecodedFrame& out);
    bool reopenCodec();

    AVFormatContext* format_ = nullptr;
    AVCodecContext* codec_ = nullptr;
    const AVCodec* decoder_ = nullptr;
    const AVCodec* softwareDecoder_ = nullptr; // FFmpeg's own choice, before any VA-API switch
    uint32_t hwFailures_ = 0;
    AVBufferRef* hwDevice_ = nullptr; // our reference, for a re-opened context
    AVPacket* packet_ = nullptr;
    SwsContext* sws_ = nullptr;
    int streamIndex_ = -1;
    double timeBase_ = 0;
    double startOffset_ = 0;   // the container's start_time: media times count from it (MPEG-TS starts late)
    double lastPts_ = 0;
    bool havePts_ = false;
    bool draining_ = false;
    uint64_t frameIndex_ = 0;
    pipeline::ColorDescription streamColor_{};
    StreamInfo info_{};
    std::unique_ptr<V4l2Capture> capture_;
    double captureEpoch_ = -1;
    std::string capturePath_;
    uint32_t silentPeriods_ = 0;   // consecutive 2 s periods without a capture frame
    bool captureDown_ = false;     // the last reopen failed: retried twice a second
    uint32_t reopenFailures_ = 0;
    uint32_t deviceErrors_ = 0;   // reads failing in a row (restarts back off after a few)
    uint32_t freshFrames_ = 120;   // frames since a restart (counted to 120: then settled)
    void reopenCapture();

    // Repeated pictures of a live source (a 30 fps game behind a 60 Hz capture shows each
    // picture twice): dropped, so frame generation pairs real pictures at their real interval
    // instead of interpolating between two equal ones and then across a doubled step.
    bool isRepeat(const AVFrame* frame, double seconds);
    bool dropRepeats_ = true;      // VEYRA_CAPTURE_DEDUP=0 keeps them
    std::vector<uint8_t> kept_;    // first plane of the last kept picture
    int keptWidth_ = 0, keptHeight_ = 0, keptFormat_ = -1;
    double keptSeconds_ = -1;
    uint64_t repeatsSkipped_ = 0, picturesKept_ = 0;
    double repeatsLogged_ = -1;
};

} // namespace veyra::lnx::media
