// SPDX-License-Identifier: GPL-3.0-only
#include "app/Exporter.h"

#include "common/Log.h"
#include "engine/EffectChain.h"
#include "engine/LutLibrary.h"
#include "engine/YuvIngest.h"
#include "fg/FrameInterpolator.h"
#include "gfx/ComputePass.h"
#include "gfx/VulkanContext.h"
#include "media/VideoDecoder.h"
#include "media/VideoEncoder.h"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/hwcontext.h>
#include <libavutil/opt.h>
#include <libavutil/pixdesc.h>
}

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <deque>
#include <filesystem>
#include <format>
#include <memory>
#include <vector>

namespace veyra::lnx::app {
namespace {
constexpr const char* kComponent = "export";
constexpr uint32_t kSlots = 3;
constexpr int kTimeBase = 90000;

std::string averror(int code)
{
    char buffer[AV_ERROR_MAX_STRING_SIZE]{};
    av_strerror(code, buffer, sizeof(buffer));
    return buffer;
}

float bits(uint32_t v) { return std::bit_cast<float>(v); }

struct FormatIn { void operator()(AVFormatContext* c) const { avformat_close_input(&c); } };
struct PacketDel { void operator()(AVPacket* p) const { av_packet_free(&p); } };

// Muxer + optional stream-copied audio.
struct Output {
    AVFormatContext* format = nullptr;
    AVStream* video = nullptr;
    std::unique_ptr<AVFormatContext, FormatIn> audioIn;
    int audioIndex = -1;
    int64_t audioStart = 0;   // the input's start_time (AV_TIME_BASE): video times count from it
    AVStream* audio = nullptr;
    bool audioDone = true;
    std::unique_ptr<AVPacket, PacketDel> audioPacket{av_packet_alloc()};
    bool headerWritten = false, trailerWritten = false;

    ~Output()
    {
        if (format) {
            // A failure after the header (GPU setup, effects): close the container properly
            // instead of leaving a header-only file.
            if (headerWritten && !trailerWritten) av_write_trailer(format);
            if (!(format->oformat->flags & AVFMT_NOFILE)) avio_closep(&format->pb);
            avformat_free_context(format);
        }
    }

    // Writes stream-copied audio up to `untilSeconds` (keeps the interleaver bounded).
    bool pumpAudio(double untilSeconds)
    {
        while (!audioDone) {
            AVPacket* p = audioPacket.get();
            const int r = av_read_frame(audioIn.get(), p);
            if (r < 0) {
                audioDone = true;
                break;
            }
            if (p->stream_index != audioIndex) {
                av_packet_unref(p);
                continue;
            }
            const AVRational inTb = audioIn->streams[audioIndex]->time_base;
            // Same origin as the video (VideoDecoder subtracts the container's start_time).
            const int64_t shift = av_rescale_q(audioStart, AV_TIME_BASE_Q, inTb);
            if (p->pts != AV_NOPTS_VALUE) p->pts -= shift;
            if (p->dts != AV_NOPTS_VALUE) p->dts -= shift;
            const double t = p->pts != AV_NOPTS_VALUE ? p->pts * av_q2d(inTb) : 0.0;
            av_packet_rescale_ts(p, inTb, audio->time_base);
            p->stream_index = audio->index;
            p->pos = -1;
            const int w = av_interleaved_write_frame(format, p);
            if (w < 0) {
                log::warn(kComponent, "audio packet write: " + averror(w));
            }
            if (t > untilSeconds) break;
        }
        return true;
    }
};

} // namespace

bool runExport(const ExportOptions& options, std::string& error)
{
    using Clock = std::chrono::steady_clock;
    const auto started = Clock::now();

    // ---------------------------------------------------------------- input
    media::VideoDecoder decoder;
    if (!decoder.open(options.input, error)) {
        error = "input: " + error;
        return false;
    }
    const auto& info = decoder.info();
    uint32_t outW = options.width ? options.width : info.width;
    uint32_t outH = options.height ? options.height : info.height;
    outW &= ~1u;
    outH &= ~1u;
    if (outW < 2 || outH < 2) {
        error = "output size too small";
        return false;
    }
    const uint32_t fgMultiplier = options.fgMultiplier;
    if (fgMultiplier != 1 && fgMultiplier != 2 && fgMultiplier != 3) {
        error = "frame generation multiplier must be 1, 2 or 3";
        return false;
    }
    std::filesystem::path fgModel;
    if (fgMultiplier > 1) {
        fgModel = !options.fgModel.empty() ? std::filesystem::path(options.fgModel)
                : fg::locateRifeModel(fgMultiplier > 2 ? "rife_v4.22_lite.onnx" : "rife_v4.26.onnx");
        if (fgModel.empty() || !std::filesystem::is_regular_file(fgModel)) {
            error = "frame generation: RIFE model not found (see docs/LINUX.md, Frame generation)";
            return false;
        }
    }
    const AVRational sourceRate = info.fps > 0 ? av_d2q(info.fps, 1000000) : AVRational{30, 1};
    const AVRational frameRate = av_mul_q(sourceRate, AVRational{int(fgMultiplier), 1});

    // ---------------------------------------------------------------- encoder
    media::EncoderRequest request;
    if (!options.encoder.empty()) request.candidates.push_back(options.encoder);
    else request.candidates = {"av1_vaapi", "libsvtav1", "libopenh264", "libvpx-vp9", "ffv1"};
    request.explicitChoice = !options.encoder.empty();
    request.width = outW;
    request.height = outH;
    request.frameRate = frameRate;
    request.timeBase = kTimeBase;
    request.quality = options.quality;
    request.label = kComponent;
    request.container = av_guess_format(nullptr, options.output.c_str(), nullptr);
    if (!request.container) {
        error = "unknown output container for " + options.output;
        return false;
    }
    media::VideoEncoder encoder;
    if (!encoder.open(request, error)) return false;
    AVCodecContext* enc = encoder.context();

    // ---------------------------------------------------------------- muxer
    Output out;
    if (avformat_alloc_output_context2(&out.format, nullptr, nullptr, options.output.c_str()) < 0) {
        error = "output container";
        return false;
    }
    out.video = avformat_new_stream(out.format, nullptr);
    avcodec_parameters_from_context(out.video->codecpar, enc);
    out.video->time_base = enc->time_base;
    out.video->avg_frame_rate = frameRate;
    if (options.audio) {
        AVFormatContext* in = nullptr;
        if (avformat_open_input(&in, options.input.c_str(), nullptr, nullptr) == 0 &&
            avformat_find_stream_info(in, nullptr) >= 0) {
            out.audioIn.reset(in);
            out.audioStart = in->start_time != AV_NOPTS_VALUE ? in->start_time : 0;
            out.audioIndex = av_find_best_stream(in, AVMEDIA_TYPE_AUDIO, -1, -1, nullptr, 0);
            if (out.audioIndex >= 0) {
                AVCodecParameters* par = in->streams[out.audioIndex]->codecpar;
                if (avformat_query_codec(out.format->oformat, par->codec_id, FF_COMPLIANCE_NORMAL) == 1) {
                    for (unsigned i = 0; i < in->nb_streams; ++i)
                        in->streams[i]->discard = int(i) == out.audioIndex ? AVDISCARD_DEFAULT : AVDISCARD_ALL;
                    out.audio = avformat_new_stream(out.format, nullptr);
                    avcodec_parameters_copy(out.audio->codecpar, par);
                    out.audio->codecpar->codec_tag = 0;
                    out.audio->time_base = in->streams[out.audioIndex]->time_base;
                    out.audioDone = false;
                    log::info(kComponent, std::format("audio: stream copy {}", avcodec_get_name(par->codec_id)));
                } else {
                    log::warn(kComponent, std::format("audio: {} does not fit this container; exported without audio",
                        avcodec_get_name(par->codec_id)));
                }
            }
        } else if (in) {
            avformat_close_input(&in);
        }
    }
    if (!(out.format->oformat->flags & AVFMT_NOFILE)) {
        const int r = avio_open(&out.format->pb, options.output.c_str(), AVIO_FLAG_WRITE);
        if (r < 0) {
            error = "open output: " + averror(r);
            return false;
        }
    }
    if (const int r = avformat_write_header(out.format, nullptr); r < 0) {
        error = "write header: " + averror(r);
        return false;
    }
    out.headerWritten = true;

    // ---------------------------------------------------------------- GPU
    gfx::VulkanContext gpu;
    gfx::ContextDesc desc;
    desc.validation = options.validation;
    desc.commandSlotCount = kSlots;
    if (!gpu.initialize(desc, error)) return false;
    engine::YuvIngest ingest;
    engine::EffectChain effects;
    gfx::ComputePass encodeSrgb, toNv12;
    const auto shader = [&](const char* n) { return (std::filesystem::path(options.shaderDir) / n).string(); };
    if (!ingest.create(gpu, options.shaderDir, error) || !effects.create(gpu, options.shaderDir, error) ||
        !encodeSrgb.create(gpu, shader("ScaleBlit.spv"), error) || !toNv12.create(gpu, shader("RgbToNv12.spv"), error))
        return false;
    effects.setLutResolver(engine::lutResolver());
    if (!effects.setSettings(options.effects)) {
        error = "invalid effect settings";
        return false;
    }
    log::info(kComponent, "effects: " + effects.describe());
    gfx::Image working, encoded, yPlane, uvPlane;
    const VkImageUsageFlags storage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    if (!gpu.createImage2D(outW, outH, VK_FORMAT_R16G16B16A16_SFLOAT, storage, encoded, "export-encoded") ||
        !gpu.createImage2D(outW, outH, VK_FORMAT_R8_UNORM, storage, yPlane, "export-y") ||
        !gpu.createImage2D(outW / 2, outH / 2, VK_FORMAT_R8G8_UNORM, storage, uvPlane, "export-uv")) {
        error = "export images";
        return false;
    }
    const size_t lumaBytes = size_t(outW) * outH, frameBytes = lumaBytes * 3 / 2;
    gfx::Buffer readback[kSlots];
    for (auto& b : readback)
        if (!gpu.createBuffer(frameBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, b, "export-readback")) {
            error = "readback buffer";
            return false;
        }
    // Graded output gets 1-LSB dither like the Windows encoders; an untouched
    // picture keeps exact code values.
    const float dither = effects.active() ? 1.0f / 255.0f : 0.0f;

    // ---------------------------------------------------------------- loop
    struct InFlight { uint32_t slot; uint64_t value; double pts; };
    std::deque<InFlight> inFlight;
    uint64_t encoded_frames = 0, submitted = 0;
    double lastPts = -1;
    bool havePts = false;   // pts can start below 0 (an MP4 edit list's pre-roll)
    const media::VideoEncoder::PacketSink writePacket = [&](AVPacket* packet) {
        av_packet_rescale_ts(packet, enc->time_base, out.video->time_base);
        packet->stream_index = out.video->index;
        const double t = packet->dts != AV_NOPTS_VALUE ? packet->dts * av_q2d(out.video->time_base) : 0.0;
        out.pumpAudio(t + 0.5);
        if (const int w = av_interleaved_write_frame(out.format, packet); w < 0) {
            error = "write: " + averror(w);
            return false;
        }
        return true;
    };
    auto encodeOldest = [&]() -> bool {
        const InFlight f = inFlight.front();
        inFlight.pop_front();
        if (!gpu.waitValue(f.value)) {
            error = "GPU wait failed";
            return false;
        }
        // Monotonic PTS: a decoder timestamp that repeats or goes back is
        // nudged one tick forward (the encoder rejects it otherwise); logged.
        int64_t pts = std::llround(f.pts * kTimeBase);
        if (havePts && pts <= int64_t(lastPts)) {
            log::warn(kComponent, std::format("non-increasing pts {:.4f}s after {:.4f}s; +1 tick", f.pts, lastPts / kTimeBase));
            pts = int64_t(lastPts) + 1;
        }
        lastPts = double(pts);
        havePts = true;
        if (!encoder.encodeNv12(static_cast<const uint8_t*>(readback[f.slot].mapped), pts, writePacket, error)) return false;
        ++encoded_frames;
        return true;
    };

    // ScaleBlit (linear -> sRGB at the output size) -> RgbToNv12 -> readback, for one picture.
    auto recordEncode = [&](const gfx::CommandFrame& cmd, gfx::Image& source) -> bool {
        gfx::VulkanContext::transition(cmd.cmd, encoded, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        const float c[8] = {bits(source.width), bits(source.height), bits(outW), bits(outH), 1.0f, 0, 0, 0};
        const gfx::PassResource rs[] = {gfx::PassResource::srv(0, source.view), gfx::PassResource::uav(0, encoded.view)};
        bool done = encodeSrgb.dispatch(cmd, rs, c, sizeof(c), (outW + 15) / 16, (outH + 15) / 16);
        gfx::VulkanContext::transition(cmd.cmd, encoded, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        gfx::VulkanContext::transition(cmd.cmd, yPlane, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        gfx::VulkanContext::transition(cmd.cmd, uvPlane, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        const float n[8] = {bits(outW), bits(outH), 0, std::bit_cast<float>(dither), 0, 0, 0, 0};
        const gfx::PassResource rn[] = {gfx::PassResource::srv(0, encoded.view), gfx::PassResource::uav(0, yPlane.view),
            gfx::PassResource::uav(1, uvPlane.view)};
        done = done && toNv12.dispatch(cmd, rn, n, sizeof(n), (outW + 15) / 16, (outH + 15) / 16);
        for (gfx::Image* plane : {&yPlane, &uvPlane})
            gfx::VulkanContext::transition(cmd.cmd, *plane, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_2_COPY_BIT,
                VK_ACCESS_2_TRANSFER_READ_BIT);
        VkBufferImageCopy region{};
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageExtent = {outW, outH, 1};
        vkCmdCopyImageToBuffer(cmd.cmd, yPlane.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readback[cmd.slot].buffer, 1, &region);
        region.bufferOffset = lumaBytes;
        region.imageExtent = {outW / 2, outH / 2, 1};
        vkCmdCopyImageToBuffer(cmd.cmd, uvPlane.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readback[cmd.slot].buffer, 1, &region);
        // The encoder reads the mapped buffer on the host after the timeline wait.
        VkMemoryBarrier2 toHost{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        toHost.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        toHost.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        toHost.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
        toHost.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
        VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dependency.memoryBarrierCount = 1;
        dependency.pMemoryBarriers = &toHost;
        vkCmdPipelineBarrier2(cmd.cmd, &dependency);
        return done;
    };
    auto submitEncode = [&](const gfx::CommandFrame& cmd, bool recorded, double pts) -> bool {
        uint64_t value = 0;
        if (!gpu.submitFrame(cmd, VK_NULL_HANDLE, 0, VK_NULL_HANDLE, value) || !recorded) {
            error = "GPU record failed";
            return false;
        }
        inFlight.push_back({cmd.slot, value, pts});
        return true;
    };
    fg::FrameInterpolator interpolator;
    gfx::Image fgPicture;
    double previousPts = 0;
    uint64_t fgFrames = 0;

    auto lastReport = Clock::now();
    const double duration = info.durationSeconds;
    bool ok = true, first = true;
    for (;;) {
        if (options.cancel && options.cancel->load()) {
            error = "cancelled";
            ok = false;
            break;
        }
        media::DecodedFrame frame;
        const auto r = decoder.next(frame);
        if (r == media::VideoDecoder::Result::Error) {
            error = "decode error";
            ok = false;
            break;
        }
        if (r == media::VideoDecoder::Result::End) break;
        engine::YuvPlanesView planes;
        if (!engine::describeFrame(*frame.frame, planes)) {
            error = "decoded frame has no upload layout";
            ok = false;
            break;
        }
        if (inFlight.size() == kSlots && !(ok = encodeOldest())) break;
        if (!working.valid() || working.width != planes.width || working.height != planes.height) {
            gpu.waitIdle();
            gpu.destroyImage(working);
            if (!gpu.createImage2D(planes.width, planes.height, VK_FORMAT_R16G16B16A16_SFLOAT, storage, working, "export-working")) {
                error = "working image";
                ok = false;
                break;
            }
            first = true; // explicit reset on resize
        }
        gfx::CommandFrame cmd;
        if (!gpu.beginFrame(cmd)) { error = "beginFrame"; ok = false; break; }
        bool recorded = ingest.record(cmd, planes, frame.color, working);
        effects.setFrameInfo(submitted + 1, frame.ptsSeconds * 1000.0, first);
        gfx::Image* result = recorded ? effects.record(cmd, working, outW, outH, first) : nullptr;
        const bool reset = first;
        first = false;
        if (!result) {
            error = "GPU record failed";
            ok = false;
            break;
        }
        // Frame generation: the pictures between the previous frame and this one go out first.
        uint32_t generated = 0;
        if (fgMultiplier > 1) {
            if (!interpolator.ready() || interpolator.width() != result->width || interpolator.height() != result->height) {
                gpu.waitIdle();
                fg::InterpolatorConfig config;
                config.model = fgModel;
                config.scale = options.fgScale;
                config.borderRepair = options.fgEdgeRepair;
                config.width = result->width;
                config.height = result->height;
                gpu.destroyImage(fgPicture);
                if (!interpolator.initialize(gpu, options.shaderDir, config, error) ||
                    !gpu.createImage2D(result->width, result->height, VK_FORMAT_R16G16B16A16_SFLOAT, storage, fgPicture, "export-fg")) {
                    error = "frame generation: " + error;
                    ok = false;
                    break;
                }
            }
            if (reset) interpolator.reset();
            recorded = interpolator.push(cmd, *result) >= 0;
            if (interpolator.hasPair()) {
                for (uint32_t j = 1; j < fgMultiplier && recorded && ok; ++j) {
                    const float t = float(j) / float(fgMultiplier);
                    recorded = interpolator.generate(cmd, t, fgPicture) && recordEncode(cmd, fgPicture);
                    if (!(ok = submitEncode(cmd, recorded, previousPts + (frame.ptsSeconds - previousPts) * t))) break;
                    ++generated;
                    if (inFlight.size() == kSlots && !(ok = encodeOldest())) break;
                    if (!gpu.beginFrame(cmd)) { error = "beginFrame"; ok = false; break; }
                }
                if (!ok) break;
            }
        }
        recorded = recorded && recordEncode(cmd, *result);
        if (!(ok = submitEncode(cmd, recorded, frame.ptsSeconds))) break;
        previousPts = frame.ptsSeconds;
        fgFrames += generated;
        ++submitted;
        const auto now = Clock::now();
        if (now - lastReport >= std::chrono::seconds(1)) {
            const double elapsed = std::chrono::duration<double>(now - started).count();
            const double fraction = duration > 0 ? std::clamp(frame.ptsSeconds / duration, 0.0, 1.0) : 0.0;
            log::info(kComponent, std::format("{:.1f}% frame {} {:.1f} fps", fraction * 100, submitted, submitted / elapsed));
            if (options.progress) options.progress(fraction, submitted / elapsed);
            lastReport = now;
        }
    }
    while (ok && !inFlight.empty()) ok = encodeOldest();
    if (ok) ok = encoder.flush(writePacket, error);
    // The rest of the audio only when the video is complete: a cancelled or failed export would
    // otherwise demux (or download) the whole remaining track and carry sound past its last frame.
    out.pumpAudio(ok ? 1e18 : (havePts ? lastPts / kTimeBase : 0.0));
    gpu.waitIdle();
    if (out.headerWritten && !out.trailerWritten) {
        av_write_trailer(out.format);
        out.trailerWritten = true;
    }
    for (auto& b : readback) gpu.destroyBuffer(b);
    for (gfx::Image* i : {&working, &encoded, &yPlane, &uvPlane, &fgPicture}) gpu.destroyImage(*i);
    interpolator.shutdown();
    if (fgMultiplier > 1)
        log::info(kComponent, std::format("frame generation {}X ({}): {} generated pictures", fgMultiplier, interpolator.modelName(), fgFrames));
    effects.destroy();
    ingest.destroy();
    encodeSrgb.destroy();
    toNv12.destroy();
    const double elapsed = std::chrono::duration<double>(Clock::now() - started).count();
    log::write(ok ? log::Level::Info : log::Level::Error, kComponent,
        std::format("{} {} frames in {:.1f}s ({:.1f} fps) -> {}", ok ? "done" : "stopped", encoded_frames, elapsed,
            encoded_frames / std::max(elapsed, 1e-3), options.output));
    if (ok && options.progress) options.progress(1.0, encoded_frames / std::max(elapsed, 1e-3));
    return ok;
}

} // namespace veyra::lnx::app
