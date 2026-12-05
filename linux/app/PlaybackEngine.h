#pragma once

// Linux playback engine: decode threads (video + audio), bounded frame queue,
// audio-master clock, and the GPU work of one displayed frame (YUV ingest ->
// effect chain -> sRGB encode into the image Qt Quick shows).
//
// It owns no window. VideoView (a QQuickItem) asks tick() whether a new frame
// is due, and records the GPU work into Qt Quick's frame command buffer.
//
// Queues are bounded; a late frame is dropped and counted, never shown out of
// order; PTS is never fabricated beyond the decoder's documented +1/fps
// fallback for frames without a timestamp.

#include "app/FgPlayback.h"
#include "app/LiveRecorder.h"
#include "app/VirtualCameraOutput.h"
#include "engine/EffectChain.h"
#include "engine/YuvIngest.h"
#include "gfx/ComputePass.h"
#include "gfx/VulkanContext.h"
#include "media/AudioDecoder.h"
#include "media/AudioOutput.h"
#include "media/CaptureAudio.h"
#include "media/VideoDecoder.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <thread>

namespace veyra::lnx::app {

struct PlayerOptions {
    std::string path;
    std::string shaderDir;
    bool loop = false;
    bool fullscreen = false;
    bool validation = false;
    bool audio = true;           // false: video only (--no-audio)
    float volume = 1.0f;
    bool exitAtEnd = false;      // quit when the stream ends
    double startSeconds = 0;     // >0: accurate seek before the first frame
    double exitAfterSeconds = 0; // >0: quit after this much wall time (smoke tests)
    std::string recordDirectory; // non-empty: start a live recording into it once the GPU is up
    std::string recordEncoder;
    bool virtualCamera = false;  // start the v4l2loopback camera once the GPU is up
    std::string virtualCameraDevice;
    uint32_t fgMultiplier = 1;   // frame generation (RIFE) for file playback: 2 or 3, 1 = off
    float fgScale = 0.0f;        // RIFE flow scale; 0 = automatic (FgPlayback)
    bool fgEdgeRepair = false;   // fg/BorderGuard on generated pictures
};

class PlaybackEngine {
public:
    using Clock = std::chrono::steady_clock;

    explicit PlaybackEngine(PlayerOptions options);
    ~PlaybackEngine();
    PlaybackEngine(const PlaybackEngine&) = delete;
    PlaybackEngine& operator=(const PlaybackEngine&) = delete;

    // ---- media / control (GUI thread)
    // Opens (or replaces) the input. False keeps the player empty.
    bool openMedia(const std::string& path, std::string& error);
    bool handleKey(int key); // keyboard shortcuts; false if unhandled
    void setPaused(bool paused);
    bool paused() const { return paused_; }
    // Quiet the sound before teardown (also for a live source, which ignores pause).
    void silence() { audioOut_.setPaused(true); }
    bool isLive() const { return live(); }
    bool ended() const { return ended_; }   // reached the end (no loop): nothing is playing
    void seekTo(double seconds);
    void setVolume(float volume); // 0..1.5
    float volume() const { return options_.volume; }
    void setMuted(bool muted);
    bool muted() const { return muted_; }
    double position() const { return currentPts_; }
    double duration() const;
    bool hasMedia() const { return !options_.path.empty(); }
    const std::string& mediaPath() const { return options_.path; }
    std::string mediaDescription() const;
    std::string statsLine() const { return statsLine_; }
    uint32_t beautyFaceCount() const { return effects_.beautyFaceCount(); }
    const std::string& beautyNotice() const { return effects_.beautyNotice(); }
    bool startFullscreen() const { return options_.fullscreen; }

    bool setEffects(const engine::EffectSettings& settings);
    // Re-reads the selected LUT file on the next frame (re-import under the same name).
    void reloadLut() { lutReload_ = true; effectsDirty_ = true; requestRender(); }
    const engine::EffectSettings& effects() const { return pendingEffects_; }

    // Frame generation (RIFE) for file playback: 1 = off, 2 or 3. Live sources keep 1.
    bool setFrameGeneration(uint32_t multiplier, std::string& error);
    uint32_t frameGeneration() const { return fg_.multiplier(); }
    // RIFE flow scale for playback: 0 = automatic (0.5 above 720 lines), 1, 0.5, 0.25.
    void setFrameGenerationScale(float scale);
    float frameGenerationScale() const { return options_.fgScale; }
    // One line for the panel: model, scale and rate, or why it is off.
    std::string frameGenerationStatus() const;
    // Display refresh rate: sizes the per-frame GPU budget of frame generation.
    void setRefreshRate(double hz);

    // Live recording of the presented picture and the played sound (GPU must be up).
    bool startRecording(const RecordingOptions& options, std::string& error);
    void stopRecording();
    bool recording() const { return recorder_.active(); }
    RecordingStatus recordingStatus() const { return recorder_.status(); }
    // Virtual camera (v4l2loopback) fed with the presented picture.
    bool startVirtualCamera(const VirtualCameraOptions& options, std::string& error);
    void stopVirtualCamera() { camera_.stop(); }
    bool virtualCameraActive() const { return camera_.active(); }
    VirtualCameraStatus virtualCameraStatus() const { return camera_.status(); }

    std::function<void()> mediaChanged;
    std::function<void(const engine::EffectSettings&)> effectsChanged; // after a keyboard edit
    std::function<void()> fullscreenToggleRequested;
    std::function<void()> quitRequested;
    std::function<void()> renderRequested; // something changed outside tick() (seek, pause, effects)
    // Live: called on the decode thread (under the queue lock) when a frame was queued, so the
    // GUI thread wakes at once instead of polling. Set with setFrameQueued (any thread).
    void setFrameQueued(std::function<void()> callback);

    // ---- GPU side (GUI thread, Qt Quick basic render loop)
    bool initGpu(gfx::VulkanContext& gpu, std::string& error);
    void releaseGpu();
    // Picks the frame due now. True when the display image must be updated
    // (new frame, seek, effects, resize). `waitMs`: when to tick again.
    bool tick(Clock::time_point now, int& waitMs);
    // Display (letterbox) size in pixels. A change forces the next record.
    void setDisplaySize(uint32_t width, uint32_t height);
    bool needsRecord() const;
    // Records ingest -> effects -> sRGB encode into `display` (RGBA8 UNORM,
    // STORAGE) and leaves it SHADER_READ_ONLY_OPTIMAL for Qt Quick.
    void record(const gfx::CommandFrame& frame, gfx::Image& display);
    void framePresented(); // stats: one Qt frame went out
    bool haveFrame() const { return haveFrame_; }
    double frameAspect() const { return frameAspect_; }

private:
    bool fgActive() const { return fg_.enabled() && gpu_; }
    // Live source: a capture device, or a file played as one (VEYRA_SIMULATE_LIVE=1, tests:
    // frames released at their time, no audio, no seek).
    bool live() const { return decoder_.info().live || simulateLive_; }
    // Frame generation clock: media time for files; for live sources the arrival time of the
    // pictures shifted back by the live delay (the picture after the shown one must exist).
    double fgClock(Clock::time_point now);
    void recordFrameGeneration(const gfx::CommandFrame& frame, gfx::Image& display);
    bool ingestPending(const gfx::CommandFrame& frame, Clock::time_point now, double& pts, bool& discontinuity);
    void blitToDisplay(const gfx::CommandFrame& frame, gfx::Image& source, gfx::Image& display);
    void decodeLoop();
    void audioLoop();
    void requestSeek(double seconds);
    void seekAudio(double seconds); // thread-safe: flushes the output and re-targets the audio decoder
    double mediaTime(Clock::time_point now);
    void stopDecoder();
    void requestRender() { if (renderRequested) renderRequested(); }

    PlayerOptions options_;
    media::VideoDecoder decoder_;

    // Decode thread and its bounded queue.
    static constexpr size_t kQueueDepth = 6;
    std::thread decodeThread_;
    std::mutex queueMutex_;
    std::condition_variable queueSpace_;
    std::deque<media::DecodedFrame> queue_;
    std::atomic<bool> stop_{false};
    bool decoderEnded_ = false;           // guarded by queueMutex_
    std::optional<double> seekTarget_;    // guarded by queueMutex_
    uint64_t seekGeneration_ = 0;         // guarded by queueMutex_

    // Declared before the audio output: the output (and its tap callbacks) goes first.
    LiveRecorder recorder_;
    VirtualCameraOutput camera_;

    // Audio: own demuxer + decode thread, PipeWire output, master clock while it plays.
    media::AudioDecoder audioDecoder_;
    media::AudioOutput audioOut_;
    media::CaptureAudio captureAudio_;   // live capture: the card's own sound
    std::thread audioThread_;
    std::mutex audioMutex_;
    std::condition_variable audioWake_;
    std::optional<double> audioSeek_;     // guarded by audioMutex_
    bool audioEnded_ = false;             // guarded by audioMutex_
    bool audioActive_ = false;
    bool muted_ = false;

    // GPU state.
    gfx::VulkanContext* gpu_ = nullptr;
    engine::YuvIngest ingest_;
    engine::EffectChain effects_;
    gfx::ComputePass encode_;             // ScaleBlit: linear -> sRGB at the display size
    gfx::Image working_;                  // RGBA16F linear working image
    engine::EffectSettings pendingEffects_;
    std::optional<media::DecodedFrame> pending_; // due frame waiting for the next record()
    bool effectsDirty_ = true;
    bool lutReload_ = false;
    uint64_t frameSerial_ = 0;            // +1 per new picture (beauty tracking)
    bool historyReset_ = true;            // seek / new stream / resize: drop temporal history
    bool displayDirty_ = true;
    bool haveFrame_ = false;
    uint32_t displayW_ = 0, displayH_ = 0;
    double frameAspect_ = 16.0 / 9.0;

    // Playback clock: media time = anchorPts + (now - anchorTime) while playing.
    bool paused_ = false;
    bool clockStarted_ = false;
    double anchorPts_ = 0;
    Clock::time_point anchorTime_{};
    double currentPts_ = 0;
    uint64_t appliedSeekGeneration_ = 0;
    Clock::time_point started_ = Clock::now();
    bool ended_ = false;

    // Frame generation (file playback).
    FgPlayback fg_;
    bool fgNeedsRecord_ = false;
    uint64_t fgGeneratedSeen_ = 0, fgLateSeen_ = 0;
    std::string fgRate_, fgNotice_;   // panel status
    bool simulateLive_ = false;
    // Live frame generation: arrival times (seconds since started_), their interval, the delay.
    double lastArrival_ = -1, arrivalInterval_ = 1.0 / 60.0, liveDelay_ = 2.0 / 60.0;
    // Live latency (per stats window): driver timestamp -> queued, queued -> recorded.
    double latencyCaptureMs_ = 0, latencyQueueMs_ = 0, latencyDriverMs_ = 0;
    uint32_t latencyCount_ = 0;

    // Stats (once per second).
    uint64_t shown_ = 0, presents_ = 0;
    std::atomic<uint64_t> dropped_{0};
    std::function<void()> frameQueued_;   // guarded by queueMutex_
    double captureSoundSeconds_ = 0;      // live: capture -> queued, smoothed (sound delay)
    void updateCaptureSoundDelay(double captureSeconds);
    double captureOffset_ = -1;           // live: arrival - driver timestamp, smoothed (s)   // also counted on the decode thread
    uint64_t shownWindow_ = 0, presentsWindow_ = 0;
    // Frame generation cadence: refreshes between consecutive new pictures (1, 2, 3, 4+), from
    // the swap times. At 2X of a 30 fps source on 120 Hz every picture should hold 2.
    bool pictureThisFrame_ = false;
    // Frame generation picks pictures against a steady refresh grid locked to the record times:
    // the raw record time jitters by about a millisecond, and with pictures due right at a
    // refresh boundary that made them alternate between 1 and 3 refreshes on screen.
    Clock::time_point frameGrid(Clock::time_point now);
    Clock::time_point grid_{};
    Clock::time_point lastPictureSwap_{};
    uint64_t cadence_[4] = {};
    Clock::time_point statsTime_ = Clock::now();
    double ingestMsWindow_ = 0, effectsMsWindow_ = 0;
    std::string statsLine_;
};

} // namespace veyra::lnx::app
