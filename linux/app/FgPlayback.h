#pragma once

// Frame generation during file playback (RIFE, fg/FrameInterpolator).
//
// One RIFE run costs more than a display refresh (about 26 ms at 1920x1088 on
// an RX 7700), and the network shares the GPU queue with Qt Quick. So:
//   - the player hands source pictures over ahead of their time (the decoder
//     already runs ahead); each one is packed into the interpolator ring and
//     its m-1 in-between pictures become jobs scheduled between the two
//     source times;
//   - work() runs the network a few steps per frame, within a millisecond
//     budget measured against the per-step GPU times (profiled once on the
//     first job, estimated from the plan until then);
//   - present() returns the newest picture that is due and ready. A generated
//     picture that is not ready when the next one is due is skipped and
//     counted (late); source pictures are always ready, so playback never
//     waits for the network.
// Bounded: at most kAhead source pictures are scheduled beyond the one shown,
// which keeps every referenced ring slot alive (FrameInterpolator::kSlots).
// Live sources are not interpolated (B must really arrive before the pictures
// between A and B exist; a live source has no frames ahead).

#include "fg/FrameInterpolator.h"
#include "gfx/VulkanContext.h"

#include <deque>
#include <filesystem>
#include <string>
#include <vector>

namespace veyra::lnx::app {

struct FgPlaybackStats {
    uint64_t generated = 0;   // in-between pictures shown
    uint64_t late = 0;        // in-between pictures skipped (not ready in time)
    uint64_t cuts = 0;        // not used yet (the cut test runs on the GPU)
};

class FgPlayback {
public:
    // Source pictures scheduled beyond the shown one. Every one of them, plus the one before
    // the first (the earlier picture of the next job), plus the one being pushed, needs a
    // ring slot of its own.
    static constexpr uint32_t kAhead = 3;
    static_assert(kAhead + 3 <= fg::FrameInterpolator::kSlots);   // live takes one more

    bool create(gfx::VulkanContext& gpu, const std::string& shaderDir);
    void destroy();

    // 1 = off; 2 or 3 pictures per source frame. The model file is located like the export's.
    bool setMultiplier(uint32_t multiplier, std::string& error);
    uint32_t multiplier() const { return multiplier_; }
    bool enabled() const { return multiplier_ > 1; }
    // Display refresh: each frame gets the refresh interval minus `reserveMs` of network work,
    // less the measured GPU time of the frame's source work (see beginSourceTiming).
    void setRefresh(double hz, double reserveMs);
    // Bracket a frame's source work (ingest, effects, addSource) with GPU timestamps. The
    // network gets that much less of the frame (heavy effects leave it less room) and the
    // wall-time estimate uses the average room per refresh.
    void beginSourceTiming(const gfx::CommandFrame& frame);
    void endSourceTiming(const gfx::CommandFrame& frame);
    double sourceMs() const { return sourceMs_; }
    // RIFE flow scale: 1, 0.5, 0.25, or 0 = automatic (0.5 above 720 picture lines).
    void setScale(float scale) { scale_ = scale; }
    // Screen-edge repair (fg/BorderGuard) of generated pictures; applies from the next (re)start.
    void setEdgeRepair(bool on) { edgeRepair_ = on; }

    // Seek / new stream / loop wrap / size change: drop the schedule and start new pairs.
    void reset();
    // New input or frame generation switched: the shown picture must not be redrawn any more.
    void forgetShown();

    // Producer: room for another source picture ahead of the shown one?
    bool wantsSource(bool live = false) const;
    // `picture`: linear RGBA16F (the effect chain result), SHADER_READ_ONLY_OPTIMAL.
    bool addSource(const gfx::CommandFrame& frame, const gfx::Image& picture, double pts, bool discontinuity, std::string& error);
    // Worker: network steps for at most the budget of estimated GPU time. A job that
    // cannot finish before its picture is due (at `mediaNow` + frames needed x refresh)
    // is not started: its picture is dropped (late) and the next job runs instead.
    // `delay`: how far mediaNow runs behind the source clock (live; 0 for files), for the
    // async latency statistics.
    bool work(const gfx::CommandFrame& frame, double mediaNow, double delay = 0.0);
    bool working() const { return !jobs_.empty(); }
    // Async compute (VulkanContext::hasAsyncCompute and VEYRA_FG_ASYNC=1): the network
    // runs whole on the compute queue beside Qt Quick's frames. Call once the frame that work()
    // and addSource() recorded into was submitted (QQuickWindow::frameSwapped).
    void afterSubmit(double mediaNow);
    bool asyncMode() const { return async_; }
    // The display delay (live: behind each picture's source time) at which in-between pictures
    // are ready in time, from the recent ones (predicted at admission and measured when ready,
    // in whole refreshes); 0 until known.
    double requiredDelaySeconds() const;

    // Consumer: the newest picture due at `mediaNow` that is ready, written into an image
    // of the picture size (SHADER_READ_ONLY_OPTIMAL); nullptr when the shown picture stays.
    gfx::Image* present(const gfx::CommandFrame& frame, double mediaNow, double& pts);
    gfx::Image* current() { return shown_; }      // last presented picture (redraws)
    bool hasEntries() const { return !entries_.empty(); }
    double firstEntryTime() const { return entries_.empty() ? 0.0 : entries_.front().time; }
    double nextEntryTime() const { return entries_.empty() ? 1e18 : entries_.front().time; }
    const FgPlaybackStats& stats() const { return stats_; }
    // Pictures per source frame actually generated (the display refresh can cap the multiplier).
    uint32_t effectiveMultiplier() const { return effective_; }
    std::string modelName() const { return interpolator_.ready() ? interpolator_.modelName() : std::string(); }
    // Wall time one in-between picture takes when its work is spread over refreshes at the
    // budget (current estimate); 0 until the network has been measured.
    double pictureWallMs() const;
    double refreshSeconds() const { return refreshMs_ / 1000.0; }

private:
    struct Entry {
        double time = 0;
        bool real = true;
        int slot = -1;          // real: interpolator slot
        int image = -1;         // generated: outputs_ index
        bool ready = true;
        uint64_t id = 0;
    };
    struct Job {
        int earlier = -1, later = -1;
        float t = 0.5f;
        int image = -1;
        uint64_t entry = 0;
        size_t step = 0;
        bool started = false;
        fg::EncoderReuse reuse = fg::EncoderReuse::None;   // chosen when it started
        // async
        bool submitted = false;
        uint64_t value = 0;     // async timeline value of its submission
        int result = -1;        // results_ index
        double submitClock = 0; // mediaNow at submission
        double time = 0;        // its picture's time
    };
    bool ensure(uint32_t width, uint32_t height, std::string& error);
    int takeImage();
    void releaseImage(int index);
    double stepCost(size_t step) const;
    // A step's cost when the encoder output is reused (Shift: one picture encoded, Same: none).
    double stepCost(size_t step, fg::EncoderReuse reuse) const;
    double jobCost(const Job& job, size_t fromStep) const;
    void readChunkTimes();
    void readSourceTimes();
    double averageBudgetMs() const;
    void dropEntry(uint64_t id);

    gfx::VulkanContext* gpu_ = nullptr;
    std::string shaderDir_;
    uint32_t multiplier_ = 1;
    std::filesystem::path model_;
    fg::FrameInterpolator interpolator_;
    std::vector<gfx::Image> outputs_;   // generated pictures (pool)
    std::vector<bool> outputBusy_;
    gfx::Image realPicture_;            // a source picture converted for display
    gfx::Image* shown_ = nullptr;
    int shownImage_ = -1;               // outputs_ index held by the shown picture

    std::deque<Entry> entries_;
    std::deque<Job> jobs_;
    uint64_t nextId_ = 1;
    int lastSlot_ = -1;
    double lastPts_ = 0;

    float scale_ = 0.0f;
    bool edgeRepair_ = false;
    uint32_t effective_ = 0;
    double budgetMs_ = 5.0, refreshMs_ = 1000.0 / 60.0;
    std::vector<double> stepMs_;        // estimated, then measured GPU time per network step
    bool profiling_ = false, measured_ = false;
    // Continuous calibration: GPU time of each frame's piece of network work against its
    // estimate, as a factor on stepMs_ (follows clock changes and reuse).
    static constexpr uint32_t kChunkSlots = 16;
    VkQueryPool chunkQueries_ = VK_NULL_HANDLE;
    double chunkEstimate_[kChunkSlots] = {};
    bool chunkPending_[kChunkSlots] = {};
    uint32_t nextChunk_ = 0;
    double timestampNs_ = 1.0;
    double factor_ = 1.0;
    uint32_t rejectStreak_ = 0;
    // GPU time of the source work in frames that ingest a picture (mean and mean deviation, ms).
    static constexpr uint32_t kSourceSlots = 8;
    VkQueryPool sourceQueries_ = VK_NULL_HANDLE;
    bool sourcePending_[kSourceSlots] = {};
    uint32_t nextSource_ = 0;
    int sourceOpen_ = -1;               // slot opened by beginSourceTiming in this frame
    bool sourceThisFrame_ = false;      // this frame ingested a picture (work() charges it)
    double sourceMs_ = 0, sourceDev_ = 0;
    double gapMs_ = 0;                  // source picture interval, EWMA
    double lastShownClock_ = -1e18;     // mediaNow when the shown picture went up (cadence hold)
    double lastShownTime_ = -1e18;      // that picture's own time

    // Async compute.
    static constexpr uint32_t kResults = 3;
    bool async_ = false;
    std::vector<gfx::Buffer> results_;
    std::vector<int> resultState_;      // 0 free, 1 in use, 2 read by the frame being submitted
    uint32_t inFlight_ = 0;
    double lagMs_ = 0;                  // submission -> result seen, EWMA
    double needMean_ = 0, needDev_ = 0; // ready time behind the entry's due time (delay included), seconds
    bool needKnown_ = false;
    void addNeed(double need);
    void waitAsyncJobs();
    bool workAsync(const gfx::CommandFrame& frame, double mediaNow, double delay);
    FgPlaybackStats stats_;
};

} // namespace veyra::lnx::app
