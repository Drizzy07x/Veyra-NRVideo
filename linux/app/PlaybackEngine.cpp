// SPDX-License-Identifier: GPL-3.0-only
#include "app/PlaybackEngine.h"
#include "engine/LutLibrary.h"

#include "common/Log.h"

#include <Qt>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <format>

extern "C" {
#include <libavutil/frame.h>
}

namespace veyra::lnx::app {
namespace {
constexpr const char* kComponent = "player";
}

PlaybackEngine::PlaybackEngine(PlayerOptions options) : options_(std::move(options)) {}

PlaybackEngine::~PlaybackEngine()
{
    stopDecoder();
    releaseGpu();
}

bool PlaybackEngine::openMedia(const std::string& path, std::string& error)
{
    // Stop and reset everything tied to the previous input (explicit reset:
    // new stream). The GPU, swapchain and effect settings stay.
    stopDecoder();
    decoder_.close();
    audioDecoder_.close();
    {
        std::lock_guard lock(queueMutex_);
        queue_.clear();
        decoderEnded_ = false;
        seekTarget_.reset();
        ++seekGeneration_;
    }
    {
        std::lock_guard lock(audioMutex_);
        audioSeek_.reset();
        audioEnded_ = false;
    }
    stop_ = false;
    audioActive_ = false;
    haveFrame_ = false;
    pending_.reset();
    ended_ = false;
    clockStarted_ = false;
    paused_ = false;
    currentPts_ = 0;
    historyReset_ = true;
    displayDirty_ = true;
    options_.path = path;
    if (!decoder_.open(path, error)) {
        options_.path.clear();
        requestRender();
        if (mediaChanged) mediaChanged();
        return false;
    }
    const auto& info = decoder_.info();
    if (info.width && info.height) frameAspect_ = double(info.width) / info.height;
    // Before the decode thread starts: it reads live() at once.
    simulateLive_ = !info.live && std::getenv("VEYRA_SIMULATE_LIVE") != nullptr;
    lastArrival_ = -1;
    captureSoundSeconds_ = 0;
    captureOffset_ = -1;
    fg_.forgetShown();   // the last picture belongs to the previous input
    if (options_.audio && !live()) {
        std::string audioError;
        if (audioDecoder_.open(options_.path, audioError) &&
            audioOut_.open(audioDecoder_.sampleRate(), media::AudioDecoder::kChannels,
                std::filesystem::path(options_.path).filename().string(), audioError)) {
            audioOut_.setVolume(muted_ ? 0.0f : options_.volume);
            audioActive_ = true;
            audioThread_ = std::thread([this] { audioLoop(); });
        } else if (!audioError.empty()) {
            log::warn(kComponent, "audio disabled: " + audioError);
        } else {
            log::info(kComponent, "no audio stream");
        }
    } else if (options_.audio && decoder_.info().live) {
        // A capture card's sound: forwarded with a ~5 ms quantum, queued as long as the picture's
        // delay (tick() keeps that up to date) so they stay in step.
        std::string audioError;
        if (audioOut_.open(media::CaptureAudio::kRate, media::CaptureAudio::kChannels, "Capture sound", audioError, 256) &&
            captureAudio_.open(options_.path, audioOut_, audioError)) {
            audioOut_.setVolume(muted_ ? 0.0f : options_.volume);
        } else {
            captureAudio_.close();
            audioOut_.close();
            if (!audioError.empty()) log::warn(kComponent, "capture sound disabled: " + audioError);
            else log::info(kComponent, "capture device has no sound card of its own");
        }
    }
    // After the audio setup: the decode thread reads audioActive_ (seekAudio on a loop wrap).
    decodeThread_ = std::thread([this] { decodeLoop(); });
    if (options_.startSeconds > 0) requestSeek(options_.startSeconds);
    options_.startSeconds = 0; // only for the first input
    requestRender();
    if (mediaChanged) mediaChanged();
    return true;
}

void PlaybackEngine::audioLoop()
{
    uint64_t generation = audioOut_.generation();
    while (!stop_) {
        std::optional<double> seek;
        {
            std::unique_lock lock(audioMutex_);
            audioWake_.wait(lock, [&] { return stop_ || audioSeek_ || !audioEnded_; });
            if (stop_) break;
            seek = audioSeek_;
            audioSeek_.reset();
            if (seek) audioEnded_ = false;
        }
        if (seek) {
            generation = audioOut_.generation(); // seekAudio() already flushed
            audioDecoder_.seek(*seek);
            continue;
        }
        audioOut_.maintain();   // PipeWire restarted under us
        media::AudioChunk chunk;
        const auto r = audioDecoder_.next(chunk);
        if (r == media::AudioDecoder::Result::Chunk) {
            audioOut_.write(std::move(chunk.samples), chunk.ptsSeconds, generation); // false: flushed meanwhile
        } else {
            if (r == media::AudioDecoder::Result::Error) log::error(kComponent, "audio decoder stopped on error");
            std::lock_guard lock(audioMutex_);
            if (!audioSeek_) audioEnded_ = true;
        }
    }
}

void PlaybackEngine::seekAudio(double seconds)
{
    if (!audioActive_) return;
    {
        std::lock_guard lock(audioMutex_);
        audioSeek_ = seconds;
    }
    audioOut_.flush(); // unblocks a waiting write and drops queued samples now
    audioWake_.notify_all();
}

double PlaybackEngine::mediaTime(Clock::time_point now)
{
    // Audio is the master clock while it has one; the wall-clock anchor follows
    // it so playback continues smoothly where audio ends or stalls.
    if (audioActive_ && clockStarted_ && !paused_) {
        if (const auto audio = audioOut_.clock(now)) {
            anchorPts_ = *audio;
            anchorTime_ = now;
        }
    }
    return anchorPts_ + std::chrono::duration<double>(now - anchorTime_).count();
}

double PlaybackEngine::duration() const { return options_.path.empty() ? 0.0 : decoder_.info().durationSeconds; }

std::string PlaybackEngine::mediaDescription() const
{
    if (options_.path.empty()) return {};
    const auto& info = decoder_.info();
    std::string text = std::format("{}x{} {} {:.3f} fps {}", info.width, info.height, info.codec, info.fps, info.pixelFormat);
    text += audioActive_ ? " | " + audioDecoder_.description()
        : captureAudio_.isOpen() ? " | " + captureAudio_.description() : " | no audio";
    return text;
}

void PlaybackEngine::setPaused(bool paused)
{
    if (paused == paused_ || options_.path.empty()) return;
    if (paused && live()) {
        // A live source cannot pause: the sound stopped, frame generation stalled and the display
        // delay ran up to its 100 ms limit (Space pressed by accident while playing).
        log::info(kComponent, "pause ignored for a live source");
        return;
    }
    paused_ = paused;
    if (audioActive_ || captureAudio_.isOpen()) audioOut_.setPaused(paused_);
    if (!paused_) clockStarted_ = false; // PauseResume: re-anchor the clock
    displayDirty_ = true;
    requestRender();
    log::info(kComponent, paused_ ? "pause" : "resume");
}

void PlaybackEngine::seekTo(double seconds)
{
    if (!options_.path.empty() && !live()) requestSeek(seconds);
}

void PlaybackEngine::setVolume(float volume)
{
    options_.volume = std::clamp(volume, 0.0f, 1.5f);
    muted_ = false;
    audioOut_.setVolume(options_.volume);
}

void PlaybackEngine::setMuted(bool muted)
{
    muted_ = muted;
    audioOut_.setVolume(muted_ ? 0.0f : options_.volume);
}

bool PlaybackEngine::setEffects(const engine::EffectSettings& settings)
{
    if (auto e = settings.validate(); !e.empty()) {
        log::warn(kComponent, "effect settings rejected: " + e);
        return false;
    }
    pendingEffects_ = settings;
    effectsDirty_ = true;
    displayDirty_ = true;
    requestRender();
    return true;
}

void PlaybackEngine::stopDecoder()
{
    {
        // Under each wait's mutex: a thread between its predicate check and its wait would
        // otherwise miss the notify and block for good (join() would hang).
        std::scoped_lock lock(queueMutex_, audioMutex_);
        stop_ = true;
    }
    queueSpace_.notify_all();
    audioWake_.notify_all();
    if (decodeThread_.joinable()) decodeThread_.join();
    captureAudio_.close();   // before the output it feeds (its maintenance thread reopens that output)
    audioOut_.close(); // wakes a blocked write
    if (audioThread_.joinable()) audioThread_.join();
}

void PlaybackEngine::decodeLoop()
{
    // After a seek the decoder restarts at the preceding keyframe; frames
    // before the target are decoded but not queued (accurate seek).
    // Live capture never waits for queue space: the oldest frame is dropped
    // (counted) so latency stays at most kQueueDepth frames.
    const bool live = this->live();
    auto released = Clock::now();   // simulated live: frames leave at their time from here
    double dropBefore = -1.0;
    bool markDiscontinuity = false; // loop wrap -> first frame after it re-anchors the clock
    bool loopFailed = false;        // the loop seek failed once: end there (until a seek works)
    while (!stop_) {
        std::optional<double> seek;
        uint64_t generation = 0;
        {
            std::unique_lock lock(queueMutex_);
            if (!live)
                queueSpace_.wait(lock, [&] { return stop_ || seekTarget_ || (!decoderEnded_ && queue_.size() < kQueueDepth); });
            if (stop_) break;
            seek = seekTarget_;
            seekTarget_.reset();
            generation = seekGeneration_;
            if (seek) {
                queue_.clear();
                decoderEnded_ = false;
            }
        }
        if (seek) {
            released = Clock::now() - std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(*seek));
            dropBefore = decoder_.seek(*seek) ? *seek : -1.0;
            if (dropBefore >= 0) loopFailed = false;
            markDiscontinuity = false;
            continue;
        }
        media::DecodedFrame frame;
        const auto r = decoder_.next(frame);
        if (simulateLive_ && r == media::VideoDecoder::Result::Frame)
            std::this_thread::sleep_until(released + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(frame.ptsSeconds)));
        frame.arrival = Clock::now();
        std::lock_guard lock(queueMutex_);
        if (generation != seekGeneration_) continue; // a seek landed meanwhile: drop stale output
        if (r == media::VideoDecoder::Result::Frame) {
            if (frame.ptsKnown && frame.ptsSeconds + 1e-3 < dropBefore) continue;
            dropBefore = -1.0;
            frame.discontinuity = markDiscontinuity;
            markDiscontinuity = false;
            if (live && queue_.size() >= kQueueDepth) {
                queue_.pop_front();
                ++dropped_;
            }
            queue_.push_back(std::move(frame));
            if (live && frameQueued_) frameQueued_();
        } else if (decoder_.info().live) {
            // No signal / transient device error: keep trying until stopped.
            queueMutex_.unlock();
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            queueMutex_.lock();
        } else if (r == media::VideoDecoder::Result::End && options_.loop && !loopFailed) {
            // Loop wrap in place: a seek request would clear the frames still queued (the end
            // of the file) and the audio tail. The first frame after the wrap is marked; the
            // player re-anchors its clock and restarts the audio when it takes that frame.
            queueMutex_.unlock();
            const bool wrapped = decoder_.seek(0.0);
            queueMutex_.lock();
            if (!wrapped) {
                // A source that cannot seek (a pipe, a server without ranges) would retry at once
                // forever: end the playback instead.
                log::warn(kComponent, "loop: the source cannot seek back to the start; stopping at its end");
                loopFailed = true;
                continue;
            }
            markDiscontinuity = true;
            released = Clock::now();
        } else {
            decoderEnded_ = true;
            if (r == media::VideoDecoder::Result::Error) log::error(kComponent, "decoder stopped on error");
            else log::info(kComponent, "end of stream");
            if (live) {
                // Live never waits on queueSpace_ (a simulated live file at its end): do not spin.
                queueMutex_.unlock();
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
                queueMutex_.lock();
            }
        }
    }
}

void PlaybackEngine::requestSeek(double seconds)
{
    const double duration = decoder_.info().durationSeconds;
    seconds = std::max(0.0, duration > 0 ? std::min(seconds, duration - 0.5) : seconds);
    {
        std::lock_guard lock(queueMutex_);
        seekTarget_ = seconds;
        ++seekGeneration_;
        queue_.clear();
    }
    pending_.reset();   // a frame from before the seek must not be shown (and use up historyReset_)
    queueSpace_.notify_all();
    seekAudio(seconds);
    clockStarted_ = false; // re-anchor on the first frame after the seek (explicit reset)
    historyReset_ = true;  // temporal effects must not blend across the jump
    displayDirty_ = true;
    requestRender();
    log::info(kComponent, std::format("seek -> {:.2f}s", seconds));
}

bool PlaybackEngine::handleKey(int key)
{
    switch (key) {
    case Qt::Key_Space: setPaused(!paused_); break;
    case Qt::Key_Left: seekTo(currentPts_ - 5); break;
    case Qt::Key_Right: seekTo(currentPts_ + 5); break;
    case Qt::Key_Down: seekTo(currentPts_ - 60); break;
    case Qt::Key_Up: seekTo(currentPts_ + 60); break;
    case Qt::Key_F: case Qt::Key_F11: if (fullscreenToggleRequested) fullscreenToggleRequested(); break;
    case Qt::Key_Q: if (quitRequested) quitRequested(); break;
    case Qt::Key_M: setMuted(!muted_); log::info(kComponent, muted_ ? "mute" : "unmute"); break;
    case Qt::Key_G: { // frame generation: off -> 2X -> 3X -> off
        const uint32_t next = fg_.multiplier() >= 3 ? 1 : fg_.multiplier() + 1;
        std::string error;
        if (!setFrameGeneration(next, error)) log::warn(kComponent, "frame generation: " + error);
        break;
    }
    case Qt::Key_9: case Qt::Key_0: case Qt::Key_Minus: case Qt::Key_Plus: case Qt::Key_Equal: {
        const bool up = key == Qt::Key_0 || key == Qt::Key_Plus || key == Qt::Key_Equal;
        setVolume(options_.volume + (up ? 0.05f : -0.05f));
        log::info(kComponent, std::format("volume {:.0f}%", options_.volume * 100));
        break;
    }
    case Qt::Key_D: case Qt::Key_C: case Qt::Key_A: case Qt::Key_N:
    case Qt::Key_BracketLeft: case Qt::Key_BracketRight: {
        using veyra::engine::AntiAliasMethod;
        auto s = pendingEffects_;
        switch (key) {
        case Qt::Key_D: s.denoiseEnabled = !s.denoiseEnabled; break;
        case Qt::Key_C: s.color.enabled = !s.color.enabled; break;
        case Qt::Key_A: // off -> FXAA -> SMAA -> MLAA -> off
            if (!s.antiAlias.enabled) { s.antiAlias.enabled = true; s.antiAlias.method = AntiAliasMethod::Fxaa; s.antiAlias.quality = 1; }
            else if (s.antiAlias.method == AntiAliasMethod::Fxaa) { s.antiAlias.method = AntiAliasMethod::Smaa; s.antiAlias.quality = 2; }
            else if (s.antiAlias.method == AntiAliasMethod::Smaa) { s.antiAlias.method = AntiAliasMethod::Mlaa; s.antiAlias.quality = 0; }
            else s.antiAlias.enabled = false;
            // Temporal accumulation only exists on SMAA; leaving it set elsewhere fails validation
            // and the key would stay stuck on SMAA T2x.
            if (s.antiAlias.method != AntiAliasMethod::Smaa) s.antiAlias.temporal = veyra::engine::AntiAliasTemporal::Off;
            break;
        case Qt::Key_N:
            s.upscaler = s.upscaler == engine::Upscaler::Nis ? engine::Upscaler::Bilinear : engine::Upscaler::Nis;
            break;
        case Qt::Key_BracketLeft: s.nisSharpness = std::max(0.0f, s.nisSharpness - 0.05f); break;
        case Qt::Key_BracketRight: s.nisSharpness = std::min(1.0f, s.nisSharpness + 0.05f); break;
        }
        if (setEffects(s) && effectsChanged) effectsChanged(s);
        break;
    }
    default: return false;
    }
    return true;
}

bool PlaybackEngine::initGpu(gfx::VulkanContext& gpu, std::string& error)
{
    gpu_ = &gpu;
    effects_.setLutResolver(engine::lutResolver());
    if (!ingest_.create(gpu, options_.shaderDir, error) || !effects_.create(gpu, options_.shaderDir, error) ||
        !encode_.create(gpu, (std::filesystem::path(options_.shaderDir) / "ScaleBlit.spv").string(), error) ||
        !recorder_.create(gpu, options_.shaderDir, error) || !camera_.create(gpu, options_.shaderDir, error) ||
        !fg_.create(gpu, options_.shaderDir))
        return false;
    fg_.setScale(options_.fgScale);
    fg_.setEdgeRepair(options_.fgEdgeRepair);
    if (options_.fgMultiplier > 1) {
        std::string fgError;
        if (!setFrameGeneration(options_.fgMultiplier, fgError)) log::error(kComponent, "frame generation: " + fgError);
    }
    effectsDirty_ = displayDirty_ = true;
    if (!options_.recordDirectory.empty()) {
        RecordingOptions r;
        r.directory = options_.recordDirectory;
        r.encoder = options_.recordEncoder;
        r.audio = options_.audio;
        std::string recordError;
        if (!startRecording(r, recordError)) log::error(kComponent, "recording: " + recordError);
    }
    if (options_.virtualCamera) {
        VirtualCameraOptions c;
        c.device = options_.virtualCameraDevice;
        std::string cameraError;
        if (!startVirtualCamera(c, cameraError)) log::error(kComponent, "virtual camera: " + cameraError);
    }
    return true;
}

void PlaybackEngine::releaseGpu()
{
    if (!gpu_) return;
    stopRecording();
    recorder_.destroy();
    camera_.destroy();
    gpu_->waitIdle();
    fg_.destroy();
    ingest_.destroy();
    effects_.destroy();
    encode_.destroy();
    gpu_->destroyImage(working_);
    gpu_ = nullptr;
}

void PlaybackEngine::setDisplaySize(uint32_t width, uint32_t height)
{
    if (width == displayW_ && height == displayH_) return;
    displayW_ = width;
    displayH_ = height;
    displayDirty_ = true;
}

bool PlaybackEngine::needsRecord() const
{
    return gpu_ && displayW_ && displayH_ && (pending_.has_value() || displayDirty_ || effectsDirty_ || fgNeedsRecord_);
}

bool PlaybackEngine::tick(Clock::time_point now, int& waitMs)
{
    waitMs = 20;
    if (options_.exitAfterSeconds > 0 && std::chrono::duration<double>(now - started_).count() >= options_.exitAfterSeconds) {
        if (quitRequested) quitRequested();
        return false;
    }
    if (options_.path.empty()) return needsRecord();

    // Pick the newest frame that is due; older due frames are dropped (late).
    bool ended = false;
    bool picked = false;
    {
        std::lock_guard lock(queueMutex_);
        ended = decoderEnded_ && queue_.empty();
        if (appliedSeekGeneration_ != seekGeneration_) {
            appliedSeekGeneration_ = seekGeneration_;
            clockStarted_ = false;
            pending_.reset(); // a frame from before the seek must not be shown
            fg_.reset();
        }
        if (fgActive()) {
            // Frame generation: source frames go to the interpolator ahead of their
            // time; what is shown is decided in record() by fg_.present().
            if (live() && !paused_) {
                // Live: a frame whose successor is already due would only be passed over, and
                // keeping it would hold every later frame back by one interval for good (the
                // queue never drains). Drop it, as without frame generation.
                const auto due = now - std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(liveDelay_));
                while (queue_.size() > 1 && queue_[1].arrival <= due) {
                    queue_.pop_front();
                    ++dropped_;
                }
            }
            // Paused: still take the first picture after a seek (clock not started), as without FG.
            if (!pending_ && !queue_.empty() && fg_.wantsSource(live()) && (!paused_ || !haveFrame_ || !clockStarted_)) {
                if (queue_.front().discontinuity) seekAudio(queue_.front().ptsSeconds);   // loop wrap
                pending_ = std::move(queue_.front());
                queue_.pop_front();
                picked = true;
            }
        } else if (live() && !queue_.empty() && !paused_) {
            // Live: newest frame now; anything older is late by definition.
            while (!queue_.empty()) {
                if (pending_) ++dropped_;
                pending_ = std::move(queue_.front());
                queue_.pop_front();
                picked = true;
            }
        } else if (!queue_.empty() && (!clockStarted_ || !paused_ || !haveFrame_)) {
            if (!clockStarted_) {
                if (!pending_) {
                    pending_ = std::move(queue_.front());
                    queue_.pop_front();
                    picked = true;
                }
            } else {
                const double mediaNow = mediaTime(now);
                while (!queue_.empty() && queue_.front().ptsSeconds <= mediaNow && !queue_.front().discontinuity) {
                    if (pending_) ++dropped_; // due earlier but not displayed yet: superseded
                    pending_ = std::move(queue_.front());
                    queue_.pop_front();
                    picked = true;
                }
                // Loop wrap: the timeline restarts, so the clock re-anchors on that
                // frame (explicit reset, like a seek) instead of racing through it.
                if (!queue_.empty() && queue_.front().discontinuity && !pending_) {
                    queue_.front().discontinuity = false;
                    seekAudio(queue_.front().ptsSeconds);   // loop wrap: the audio restarts with it
                    clockStarted_ = false;
                    historyReset_ = true;
                    pending_ = std::move(queue_.front());
                    queue_.pop_front();
                    picked = true;
                }
            }
        }
        if (fgActive()) {
            const double untilNext = clockStarted_ || live() ? fg_.nextEntryTime() - fgClock(now) : 0.0;
            fgNeedsRecord_ = pending_.has_value() || (!paused_ && (fg_.working() || (fg_.hasEntries() && untilNext <= 0.0)));
            if (paused_) waitMs = 20;
            else if (fg_.working() || pending_) waitMs = 1;   // the network advances one piece per frame
            else waitMs = int(std::clamp(untilNext * 1000.0, 1.0, 20.0));   // nextEntryTime() is 1e18 when empty
        } else if (live()) waitMs = 10;   // the decode thread wakes the GUI thread (setFrameQueued)
        else if (!paused_) {
            if (queue_.empty()) waitMs = ended ? 50 : 2; // decoder behind: poll briefly
            else if (clockStarted_)
                waitMs = std::clamp(int((queue_.front().ptsSeconds - mediaTime(now)) * 1000.0), 1, 20);
            else waitMs = 1;
        }
    }
    if (picked) queueSpace_.notify_one();
    if (paused_ && clockStarted_)
        anchorTime_ = now - std::chrono::duration_cast<Clock::duration>(
            std::chrono::duration<double>(currentPts_ - anchorPts_)); // hold media time while paused
    if (ended && !ended_) {
        ended_ = true;
        if (options_.exitAtEnd && quitRequested) quitRequested();
    } else if (!ended) ended_ = false;   // a seek back from the end plays again

    const double windowSeconds = std::chrono::duration<double>(now - statsTime_).count();
    if (windowSeconds >= 1.0) {
        statsLine_ = std::format("{:.1f} fps shown · {:.1f} frames/s drawn · {} dropped · ingest {:.2f} ms · effects {:.2f} ms",
            shownWindow_ / windowSeconds, presentsWindow_ / windowSeconds, dropped_.load(),
            shownWindow_ ? ingestMsWindow_ / shownWindow_ : 0.0, shownWindow_ ? effectsMsWindow_ / shownWindow_ : 0.0);
        if (fgActive()) {
            const auto& st = fg_.stats();
            const double generated = double(st.generated - fgGeneratedSeen_) / windowSeconds;
            statsLine_ += std::format(" · FG {}X {:.1f} generated/s, {} late", fg_.multiplier(), generated, st.late);
            fgRate_ = std::format("{:.0f} generated/s, {} late", generated, st.late - fgLateSeen_);
            log::info(kComponent, std::format("fg {}X generated={:.1f}/s late={} (total) picture={:.1f} ms wall source={:.2f} ms GPU delay={:.0f} ms"
                " held 1/2/3/4+={}/{}/{}/{}",
                fg_.multiplier(), generated, st.late, fg_.pictureWallMs(), fg_.sourceMs(), liveDelay_ * 1000.0,
                cadence_[0], cadence_[1], cadence_[2], cadence_[3]));
            for (auto& c : cadence_) c = 0;
            fgGeneratedSeen_ = st.generated;
            fgLateSeen_ = st.late;
        }
        log::info(kComponent, std::format("pts={:.2f}s shown={:.1f}/s drawn={:.1f}/s dropped={} ingest={:.2f}ms/frame "
            "effects={:.2f}ms (CPU record)", currentPts_, shownWindow_ / windowSeconds, presentsWindow_ / windowSeconds,
            dropped_.load(), shownWindow_ ? ingestMsWindow_ / shownWindow_ : 0.0, shownWindow_ ? effectsMsWindow_ / shownWindow_ : 0.0));
        if (latencyCount_) {
            // Until the picture is on screen add the delay (frame generation) and the swap chain.
            const double capture = latencyCaptureMs_ / latencyCount_, queue = latencyQueueMs_ / latencyCount_;
            log::info(kComponent, std::format("live latency: driver->queued {:.1f} ms (dequeue {:.1f}), queued->recorded {:.1f} ms{}", capture,
                latencyDriverMs_ / latencyCount_, queue,
                fgActive() ? std::format(", display delay {:.1f} ms (from queued)", liveDelay_ * 1000.0) : std::string()));
            latencyCaptureMs_ = latencyQueueMs_ = latencyDriverMs_ = 0;
            latencyCount_ = 0;
        }
        if (audioActive_) {
            if (const auto audio = audioOut_.clock(now))
                log::trace(kComponent, std::format("audio clock {:.3f}s video pts {:.3f}s (A-V {:+.1f} ms)", *audio, currentPts_,
                    (*audio - currentPts_) * 1000.0));
        }
        statsTime_ = now;
        shownWindow_ = presentsWindow_ = 0;
        ingestMsWindow_ = effectsMsWindow_ = 0;
    }
    return needsRecord();
}

void PlaybackEngine::setFrameQueued(std::function<void()> callback)
{
    std::lock_guard lock(queueMutex_);
    frameQueued_ = std::move(callback);
}

void PlaybackEngine::framePresented()
{
    ++presents_;
    ++presentsWindow_;
    if (pictureThisFrame_) {
        pictureThisFrame_ = false;
        const auto swap = Clock::now();
        const double refresh = fg_.refreshSeconds();
        if (lastPictureSwap_.time_since_epoch().count() > 0 && refresh > 0) {
            const double held = std::chrono::duration<double>(swap - lastPictureSwap_).count() / refresh;
            // Longer than 8 refreshes: a pause, seek, new media or stall, not a cadence slip.
            if (held <= 8.0) ++cadence_[std::clamp(int(std::lround(held)), 1, 4) - 1];
        }
        lastPictureSwap_ = swap;
    }
    // Async frame generation: the frame is submitted, so runs that read what it packed can go.
    if (fgActive()) fg_.afterSubmit(fgClock(Clock::now()));
}

void PlaybackEngine::record(const gfx::CommandFrame& frame, gfx::Image& display)
{
    if (!gpu_ || !display.valid()) return;
    if (fgActive()) {
        recordFrameGeneration(frame, display);
        return;
    }
    const auto now = Clock::now();
    VkCommandBuffer cmd = frame.cmd;
    bool newFrame = false;
    if (pending_) {
        media::DecodedFrame next = std::move(*pending_);
        pending_.reset();
        if (live() && next.captured.time_since_epoch().count() > 0 && next.arrival >= next.captured) {
            latencyCaptureMs_ += std::chrono::duration<double, std::milli>(next.arrival - next.captured).count();
            updateCaptureSoundDelay(std::chrono::duration<double>(next.arrival - next.captured).count());
            latencyDriverMs_ += std::chrono::duration<double, std::milli>(next.dequeued - next.captured).count();
            latencyQueueMs_ += std::chrono::duration<double, std::milli>(now - next.arrival).count();
            ++latencyCount_;
        }
        engine::YuvPlanesView planes;
        if (!engine::describeFrame(*next.frame, planes)) {
            log::error(kComponent, "decoded frame has no upload layout");
        } else {
            if (!working_.valid() || working_.width != planes.width || working_.height != planes.height) {
                gpu_->waitIdle();
                gpu_->destroyImage(working_);
                historyReset_ = true; // Resize: explicit reset of temporal effects
                gpu_->createImage2D(planes.width, planes.height, VK_FORMAT_R16G16B16A16_SFLOAT,
                    VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, working_,
                    "working-rgba16f");
                const AVRational sar = next.frame->sample_aspect_ratio;
                const double sarValue = sar.num > 0 && sar.den > 0 ? double(sar.num) / sar.den : 1.0;
                frameAspect_ = double(planes.width) * sarValue / planes.height;
            }
            const auto t0 = Clock::now();
            if (working_.valid() && ingest_.record(frame, planes, next.color, working_)) {
                haveFrame_ = true;
                newFrame = true;
                ++shown_;
                ++shownWindow_;
                currentPts_ = next.ptsSeconds;
                if (!clockStarted_) {
                    clockStarted_ = true;
                    anchorPts_ = next.ptsSeconds;
                    anchorTime_ = now;
                }
            }
            ingestMsWindow_ += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        }
    }

    if (!haveFrame_) {
        // Nothing decoded yet (or no media): black.
        gfx::VulkanContext::transition(cmd, display, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_CLEAR_BIT,
            VK_ACCESS_2_TRANSFER_WRITE_BIT);
        const VkClearColorValue black{{0.0f, 0.0f, 0.0f, 1.0f}};
        const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdClearColorImage(cmd, display.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &black, 1, &range);
    } else {
        const auto t0 = Clock::now();
        if (effectsDirty_) {
            if (lutReload_) effects_.invalidateLut();
            lutReload_ = false;
            effects_.setSettings(pendingEffects_);
            effectsDirty_ = false;
        }
        // A still frame (paused / settings edit / resize) must not feed temporal history twice.
        const bool reset = historyReset_ || !newFrame;
        if (newFrame) ++frameSerial_;
        // Beauty: a redraw of the same frame keeps its faces; the history reset is separate.
        effects_.setFrameInfo(frameSerial_, currentPts_ * 1000.0, historyReset_);
        gfx::Image* result = effects_.record(frame, working_, display.width, display.height, reset);
        historyReset_ = false;
        if (!result) {
            log::error(kComponent, "effect chain failed; showing the unprocessed frame");
            pendingEffects_ = {};
            effects_.setSettings(pendingEffects_);
            result = &working_;
            gfx::VulkanContext::transition(cmd, working_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        }
        // Linear working colour -> sRGB-encoded RGBA8 at the display size
        // (ScaleBlit encodeSrgb = 1: the linear -> SDR output boundary), with
        // 1-LSB dither against banding.
        gfx::VulkanContext::transition(cmd, display, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        const float c[8] = {std::bit_cast<float>(result->width), std::bit_cast<float>(result->height),
            std::bit_cast<float>(display.width), std::bit_cast<float>(display.height), 1.0f, 1.0f / 255.0f, 0, 0};
        const gfx::PassResource r[] = {gfx::PassResource::srv(0, result->view), gfx::PassResource::uav(0, display.view)};
        encode_.dispatch(frame, r, c, sizeof(c), (display.width + 15) / 16, (display.height + 15) / 16);
        if (newFrame || effectsMsWindow_ == 0)
            effectsMsWindow_ += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    }
    gfx::VulkanContext::transition(cmd, display, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    recorder_.record(frame, display); // what is presented, only while recording
    camera_.record(frame, display);   // only while the virtual camera is on
    displayDirty_ = false;
}

bool PlaybackEngine::setFrameGeneration(uint32_t multiplier, std::string& error)
{
    fgNotice_.clear();
    fgRate_.clear();
    struct Notice {
        std::string& target;
        std::string& error;
        ~Notice() { if (!error.empty()) target = error; }
    } notice{fgNotice_, error};
    if (!fg_.setMultiplier(multiplier, error)) return false;
    options_.fgMultiplier = multiplier;
    historyReset_ = true;
    clockStarted_ = false; // re-anchor on the next picture shown
    displayDirty_ = true;
    requestRender();
    return true;
}

void PlaybackEngine::setFrameGenerationScale(float scale)
{
    options_.fgScale = scale;
    fg_.setScale(scale);
    displayDirty_ = true;
    requestRender();
}

std::string PlaybackEngine::frameGenerationStatus() const
{
    if (!fg_.enabled()) return fgNotice_;
    std::string text = std::format("{}X", fg_.multiplier());
    if (fg_.effectiveMultiplier() && fg_.effectiveMultiplier() < fg_.multiplier())
        text += std::format(" (display: {}X)", fg_.effectiveMultiplier());
    if (live()) text += std::format(" · live delay {:.0f} ms", liveDelay_ * 1000.0);
    const std::string model = fg_.modelName();
    if (!model.empty()) text += " · " + model;
    if (!fgRate_.empty()) text += " · " + fgRate_;
    if (!fgNotice_.empty()) text += " · " + fgNotice_;
    return text;
}

void PlaybackEngine::updateCaptureSoundDelay(double captureSeconds)
{
    if (!captureAudio_.isOpen()) return;
    // The picture reaches the screen after the USB transfer (driver timestamp -> queued), about
    // half a refresh until it is recorded, the frame generation delay and one refresh to be
    // presented; the sound path (two ~5 ms PipeWire quanta plus the card's) is about 10 ms.
    captureSoundSeconds_ = captureSoundSeconds_ <= 0 ? captureSeconds : 0.95 * captureSoundSeconds_ + 0.05 * captureSeconds;
    const double refresh = fg_.refreshSeconds();
    const double picture = captureSoundSeconds_ + 1.5 * refresh + (fgActive() ? liveDelay_ : 0.0);
    captureAudio_.setDelay(std::max(0.0, picture - 0.010));
}

double PlaybackEngine::fgClock(Clock::time_point now)
{
    if (live()) return std::chrono::duration<double>(now - started_).count() - liveDelay_;
    return clockStarted_ ? mediaTime(now) : fg_.firstEntryTime();
}

void PlaybackEngine::setRefreshRate(double hz)
{
    // Leave 1.5 ms of each refresh for Qt Quick, the display blit and presentation; frames
    // that ingest a picture also lose its measured GPU time (ingest, effects, pack).
    fg_.setRefresh(hz, 1.5);
}

// Ingest + effects for pending_ into working_ / the effect chain (frame generation path).
bool PlaybackEngine::ingestPending(const gfx::CommandFrame& frame, Clock::time_point now, double& pts, bool& discontinuity)
{
    (void)now;
    media::DecodedFrame next = std::move(*pending_);
    pending_.reset();
    if (live()) {
        // Live: the picture's time is its arrival. The delay keeps two frame intervals (at least
        // 20 ms) between a picture's arrival and its display, so the picture after it exists
        // before the ones in between are due.
        double arrival = std::chrono::duration<double>(next.arrival - started_).count();
        if (next.captured.time_since_epoch().count() > 0) {
            // The driver's timestamp paces pictures evenly; the arrival time carries the decode
            // thread's wake-up jitter. Keep the arrival scale with a smoothed offset.
            const double captured = std::chrono::duration<double>(next.captured - started_).count();
            const double offset = arrival - captured;
            captureOffset_ = captureOffset_ < 0 || std::abs(offset - captureOffset_) > 0.1 ? offset
                : 0.98 * captureOffset_ + 0.02 * offset;
            arrival = captured + captureOffset_;
        }
        if (lastArrival_ >= 0 && arrival > lastArrival_ && arrival - lastArrival_ < 0.25)
            arrivalInterval_ = 0.9 * arrivalInterval_ + 0.1 * (arrival - lastArrival_);
        lastArrival_ = arrival;
        if (next.captured.time_since_epoch().count() > 0 && next.arrival >= next.captured) {
            latencyCaptureMs_ += std::chrono::duration<double, std::milli>(next.arrival - next.captured).count();
            updateCaptureSoundDelay(std::chrono::duration<double>(next.arrival - next.captured).count());
            latencyDriverMs_ += std::chrono::duration<double, std::milli>(next.dequeued - next.captured).count();
            latencyQueueMs_ += std::chrono::duration<double, std::milli>(now - next.arrival).count();
            ++latencyCount_;
        }
        // With frame generation the in-between picture is due half an interval before the newer
        // picture, so the delay must also cover its computation (spread over refreshes) and one
        // refresh of margin. The target moves slowly: every change shifts the clock.
        double target = 1.25 * arrivalInterval_;
        const double need = fgActive() ? fg_.requiredDelaySeconds() : 0.0;
        if (need > 0) {
            // How far behind its source time each in-between picture can be shown, tracked from
            // the recent ones: the capture/display phase drifts slowly, so the delay follows it
            // instead of always covering the worst phase with a whole refresh.
            target = std::max(need, 0.5 * arrivalInterval_ + fg_.refreshSeconds());
        } else if (fgActive() && fg_.asyncMode()) {
            target = 0.5 * arrivalInterval_ + 0.015 + fg_.refreshSeconds();
        } else if (fgActive()) {
            const double wall = fg_.pictureWallMs() / 1000.0;
            if (wall > 0) target = std::max(target, 0.5 * arrivalInterval_ + wall + fg_.refreshSeconds());
        }
        // The 20 ms floor also covers the moment the capture/display phase wraps (the need drops
        // by a refresh at once): measured lower floors gained nothing and dropped pictures there.
        target = std::clamp(target, 0.02, 0.1);
        liveDelay_ = liveDelay_ <= 0 ? target : liveDelay_ + 0.05 * (target - liveDelay_);
        next.ptsSeconds = arrival;
        next.discontinuity = false;
    }
    engine::YuvPlanesView planes;
    if (!engine::describeFrame(*next.frame, planes)) {
        log::error(kComponent, "decoded frame has no upload layout");
        return false;
    }
    if (!working_.valid() || working_.width != planes.width || working_.height != planes.height) {
        gpu_->waitIdle();
        gpu_->destroyImage(working_);
        historyReset_ = true;
        gpu_->createImage2D(planes.width, planes.height, VK_FORMAT_R16G16B16A16_SFLOAT,
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, working_, "working-rgba16f");
        const AVRational sar = next.frame->sample_aspect_ratio;
        const double sarValue = sar.num > 0 && sar.den > 0 ? double(sar.num) / sar.den : 1.0;
        frameAspect_ = double(planes.width) * sarValue / planes.height;
    }
    const auto t0 = Clock::now();
    if (!working_.valid() || !ingest_.record(frame, planes, next.color, working_)) return false;
    ingestMsWindow_ += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    pts = next.ptsSeconds;
    discontinuity = next.discontinuity;
    return true;
}

void PlaybackEngine::blitToDisplay(const gfx::CommandFrame& frame, gfx::Image& source, gfx::Image& display)
{
    // Linear working colour -> sRGB-encoded RGBA8 at the display size, 1-LSB dither.
    gfx::VulkanContext::transition(frame.cmd, display, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    const float c[8] = {std::bit_cast<float>(source.width), std::bit_cast<float>(source.height),
        std::bit_cast<float>(display.width), std::bit_cast<float>(display.height), 1.0f, 1.0f / 255.0f, 0, 0};
    const gfx::PassResource r[] = {gfx::PassResource::srv(0, source.view), gfx::PassResource::uav(0, display.view)};
    encode_.dispatch(frame, r, c, sizeof(c), (display.width + 15) / 16, (display.height + 15) / 16);
}

PlaybackEngine::Clock::time_point PlaybackEngine::frameGrid(Clock::time_point now)
{
    const double period = fg_.refreshSeconds();
    if (grid_.time_since_epoch().count() == 0 || period <= 0) return grid_ = now;
    const double since = std::chrono::duration<double>(now - grid_).count();
    const double steps = std::round(since / period);
    const double error = since - steps * period;
    // A pause in rendering, a refresh-rate change or a jump: start the grid again.
    if (steps < 0 || steps > 600 || std::abs(error) > 0.35 * period) return grid_ = now;
    // Follow the record time slowly (the display clock and the CPU clock drift apart).
    grid_ += std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(steps * period + 0.05 * error));
    return grid_;
}

void PlaybackEngine::recordFrameGeneration(const gfx::CommandFrame& frame, gfx::Image& display)
{
    const auto now = frameGrid(Clock::now());
    VkCommandBuffer cmd = frame.cmd;
    if (pending_) {
        double pts = 0;
        bool discontinuity = false;
        fg_.beginSourceTiming(frame);
        if (ingestPending(frame, now, pts, discontinuity)) {
            if (effectsDirty_) {
                if (lutReload_) effects_.invalidateLut();
                lutReload_ = false;
                effects_.setSettings(pendingEffects_);
                effectsDirty_ = false;
            }
            const auto t0 = Clock::now();
            const bool reset = historyReset_ || discontinuity;
            effects_.setFrameInfo(++frameSerial_, pts * 1000.0, reset);
            gfx::Image* result = effects_.record(frame, working_, display.width, display.height, reset);
            historyReset_ = false;
            if (!result) {
                log::error(kComponent, "effect chain failed; effects off");
                pendingEffects_ = {};
                effects_.setSettings(pendingEffects_);
                result = &working_;
                gfx::VulkanContext::transition(cmd, working_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
            }
            effectsMsWindow_ += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            std::string error;
            if (discontinuity) clockStarted_ = false; // loop wrap: re-anchor on the first picture after it
            if (!fg_.addSource(frame, *result, pts, reset, error)) {
                log::error(kComponent, "frame generation off: " + error);
                std::string ignored;
                fg_.setMultiplier(1, ignored);
                options_.fgMultiplier = 1;
                fgNotice_ = "off: " + error;
            }
        }
        fg_.endSourceTiming(frame);
    }
    if (!fg_.work(frame, fgClock(now), live() ? liveDelay_ : 0.0)) {
        log::error(kComponent, "frame generation off: network recording failed");
        std::string ignored;
        fg_.setMultiplier(1, ignored);
        options_.fgMultiplier = 1;
        fgNotice_ = "off: network recording failed";
    }
    double pts = 0;
    gfx::Image* picture = nullptr;
    if (!paused_ || !haveFrame_ || !clockStarted_) picture = fg_.present(frame, fgClock(now), pts);
    if (picture) {
        if (!clockStarted_ && !live()) {
            clockStarted_ = true;
            anchorPts_ = pts;
            anchorTime_ = now;
        }
        haveFrame_ = true;
        currentPts_ = live() ? 0.0 : pts;
        ++shown_;
        ++shownWindow_;
        pictureThisFrame_ = true;
        blitToDisplay(frame, *picture, display);
    } else if (haveFrame_ && displayDirty_ && fg_.current()) {
        blitToDisplay(frame, *fg_.current(), display);
    } else if (!haveFrame_) {
        gfx::VulkanContext::transition(cmd, display, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_CLEAR_BIT,
            VK_ACCESS_2_TRANSFER_WRITE_BIT);
        const VkClearColorValue black{{0.0f, 0.0f, 0.0f, 1.0f}};
        const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdClearColorImage(cmd, display.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &black, 1, &range);
    }
    gfx::VulkanContext::transition(cmd, display, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    if (picture || displayDirty_) {
        recorder_.record(frame, display);
        camera_.record(frame, display);
    }
    displayDirty_ = false;
    fgNeedsRecord_ = false;
}

bool PlaybackEngine::startRecording(const RecordingOptions& options, std::string& error)
{
    if (!gpu_) {
        error = "GPU not ready";
        return false;
    }
    if (!recorder_.start(options, error)) return false;
    if (options.audio) audioOut_.setTap(&recorder_);
    displayDirty_ = true; // record the current picture even while paused
    requestRender();
    return true;
}

bool PlaybackEngine::startVirtualCamera(const VirtualCameraOptions& options, std::string& error)
{
    if (!gpu_) {
        error = "GPU not ready";
        return false;
    }
    if (!camera_.start(options, error)) return false;
    displayDirty_ = true; // feed the current picture even while paused
    requestRender();
    return true;
}

void PlaybackEngine::stopRecording()
{
    audioOut_.setTap(nullptr);
    recorder_.stop();
}

} // namespace veyra::lnx::app
