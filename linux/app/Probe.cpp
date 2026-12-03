// SPDX-License-Identifier: GPL-3.0-only
#include "app/Probe.h"

#include "media/AudioDecoder.h"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
}

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

namespace veyra::lnx::app {

int runProbe(const std::string& path)
{
    AVFormatContext* format = nullptr;
    if (avformat_open_input(&format, path.c_str(), nullptr, nullptr) < 0 || avformat_find_stream_info(format, nullptr) < 0) {
        std::fprintf(stderr, "probe: cannot open %s\n", path.c_str());
        if (format) avformat_close_input(&format);
        return 1;
    }
    struct Span { uint64_t packets = 0; int64_t first = INT64_MAX, last = INT64_MIN, lastDuration = 0; uint64_t keys = 0; };
    std::vector<Span> spans(format->nb_streams);
    AVPacket* p = av_packet_alloc();
    while (av_read_frame(format, p) >= 0) {
        // Some demuxers add streams while reading (MPEG-TS with a late PMT).
        if (p->stream_index < 0) { av_packet_unref(p); continue; }
        if (size_t(p->stream_index) >= spans.size()) spans.resize(std::max<size_t>(format->nb_streams, size_t(p->stream_index) + 1));
        Span& s = spans[size_t(p->stream_index)];
        ++s.packets;
        if (p->flags & AV_PKT_FLAG_KEY) ++s.keys;
        if (p->pts != AV_NOPTS_VALUE) {
            s.first = std::min(s.first, p->pts);
            if (p->pts >= s.last) {
                s.last = p->pts;
                s.lastDuration = p->duration;
            }
        }
        av_packet_unref(p);
    }
    av_packet_free(&p);
    std::printf("file %s format=%s\n", path.c_str(), format->iformat->name);
    for (unsigned i = 0; i < format->nb_streams; ++i) {
        const AVStream* st = format->streams[i];
        const AVCodecParameters* par = st->codecpar;
        const Span s = i < spans.size() ? spans[i] : Span{};
        const double tb = av_q2d(st->time_base);
        const bool timed = s.packets && s.first != INT64_MAX;   // packets without any pts have no span
        const double begin = timed ? s.first * tb : 0, end = timed ? (s.last + s.lastDuration) * tb : 0;
        if (par->codec_type == AVMEDIA_TYPE_VIDEO)
            std::printf("stream %u video %s %dx%d packets=%llu keyframes=%llu span=%.3f..%.3fs\n", i, avcodec_get_name(par->codec_id),
                par->width, par->height, (unsigned long long)s.packets, (unsigned long long)s.keys, begin, end);
        else if (par->codec_type == AVMEDIA_TYPE_AUDIO)
            std::printf("stream %u audio %s %d Hz %d ch packets=%llu span=%.3f..%.3fs\n", i, avcodec_get_name(par->codec_id),
                par->sample_rate, par->ch_layout.nb_channels, (unsigned long long)s.packets, begin, end);
        else
            std::printf("stream %u %s packets=%llu\n", i, av_get_media_type_string(par->codec_type), (unsigned long long)s.packets);
    }
    avformat_close_input(&format);

    media::AudioDecoder audio;
    std::string error;
    if (audio.open(path, error)) {
        double sum = 0, peak = 0;
        uint64_t samples = 0;
        media::AudioChunk chunk;
        while (audio.next(chunk) == media::AudioDecoder::Result::Chunk)
            for (float v : chunk.samples) {
                sum += double(v) * v;
                peak = std::max(peak, double(std::abs(v)));
                ++samples;
            }
        const double rms = samples ? std::sqrt(sum / double(samples)) : 0;
        auto db = [](double v) { return v > 0 ? 20 * std::log10(v) : -999.0; };
        std::printf("audio decoded %.3fs rms=%.1f dBFS peak=%.1f dBFS\n",
            samples / double(media::AudioDecoder::kChannels) / std::max(1u, audio.sampleRate()), db(rms), db(peak));
    }
    return 0;
}

} // namespace veyra::lnx::app
