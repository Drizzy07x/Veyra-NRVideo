#pragma once

// Audio demux + decode for the Linux player. Opens its own demuxer on the same
// input (independent read position, no packet routing between threads) and
// converts to interleaved float stereo at the stream's sample rate; PipeWire
// resamples to the device. Surround is downmixed by libswresample.

#include <cstdint>
#include <string>

extern "C" {
#include <libavutil/channel_layout.h>
}
#include <vector>

struct AVCodecContext;
struct AVFormatContext;
struct AVFrame;
struct AVPacket;
struct SwrContext;

namespace veyra::lnx::media {

struct AudioChunk {
    std::vector<float> samples; // interleaved, `channels` per frame
    double ptsSeconds = 0;      // time of the first sample frame
};

class AudioDecoder {
public:
    enum class Result { Chunk, End, Error };
    static constexpr uint32_t kChannels = 2;

    AudioDecoder() = default;
    ~AudioDecoder();
    AudioDecoder(const AudioDecoder&) = delete;
    AudioDecoder& operator=(const AudioDecoder&) = delete;

    // False with an empty error when the input simply has no audio stream.
    bool open(const std::string& path, std::string& error);
    void close();
    Result next(AudioChunk& out);
    // Accurate: samples before `seconds` are trimmed from the next chunks.
    bool seek(double seconds);

    uint32_t sampleRate() const { return rate_; }
    const std::string& description() const { return description_; }

private:
    bool convert(AVFrame* frame, AudioChunk& out);
    // swresample from this input layout/rate/format to float stereo at rate_ (the output's rate,
    // fixed for the stream); rebuilt when a frame arrives in another layout or rate.
    bool setupResampler(const AVChannelLayout& layout, int rate, int format);

    AVFormatContext* format_ = nullptr;
    AVCodecContext* codec_ = nullptr;
    AVPacket* packet_ = nullptr;
    AVFrame* frame_ = nullptr;
    SwrContext* swr_ = nullptr;
    AVChannelLayout swrLayout_{};
    int swrRate_ = 0, swrFormat_ = -1;
    int streamIndex_ = -1;
    double timeBase_ = 0;
    double startOffset_ = 0;   // the container's start_time: media times count from it (MPEG-TS starts late)
    uint32_t rate_ = 0;
    double nextPts_ = 0;       // continues the timeline over frames without PTS
    double trimBefore_ = -1;   // accurate seek
    bool draining_ = false;
    std::string description_;
};

} // namespace veyra::lnx::media
