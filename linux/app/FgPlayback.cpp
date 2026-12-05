// SPDX-License-Identifier: GPL-3.0-only
#include "app/FgPlayback.h"

#include "common/Log.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <format>
#include <numeric>

namespace veyra::lnx::app {
namespace {
constexpr const char* kComponent = "fg-play";
}

bool FgPlayback::create(gfx::VulkanContext& gpu, const std::string& shaderDir)
{
    gpu_ = &gpu;
    shaderDir_ = shaderDir;
    VkQueryPoolCreateInfo info{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    info.queryType = VK_QUERY_TYPE_TIMESTAMP;
    info.queryCount = kChunkSlots * 2;
    if (vkCreateQueryPool(gpu.device(), &info, nullptr, &chunkQueries_) != VK_SUCCESS) chunkQueries_ = VK_NULL_HANDLE;
    info.queryCount = kSourceSlots * 2;
    if (vkCreateQueryPool(gpu.device(), &info, nullptr, &sourceQueries_) != VK_SUCCESS) sourceQueries_ = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(gpu.physicalDevice(), &props);
    timestampNs_ = props.limits.timestampPeriod;
    // Opt-in until measured on a >60 Hz display: results are picked up one frame after they
    // complete, which at 60 Hz costs more delay than the in-frame slices.
    const char* env = std::getenv("VEYRA_FG_ASYNC");
    async_ = gpu.hasAsyncCompute() && env && env[0] == '1';
    log::info(kComponent, async_ ? "network on the async compute queue" : "network in the frame's command buffer");
    return true;
}

void FgPlayback::readChunkTimes()
{
    if (!chunkQueries_) return;
    for (uint32_t k = 0; k < kChunkSlots; ++k) {
        if (!chunkPending_[k]) continue;
        uint64_t stamps[2] = {};
        if (vkGetQueryPoolResults(gpu_->device(), chunkQueries_, k * 2, 2, sizeof(stamps), stamps, 8, VK_QUERY_RESULT_64_BIT) != VK_SUCCESS)
            continue;   // not complete yet
        chunkPending_[k] = false;
        const double ms = double(stamps[1] - stamps[0]) * timestampNs_ * 1e-6;
        if (chunkEstimate_[k] > 0.5) factor_ = std::clamp(0.85 * factor_ + 0.15 * (ms / chunkEstimate_[k]), 0.3, 3.0);
    }
}

void FgPlayback::beginSourceTiming(const gfx::CommandFrame& frame)
{
    sourceThisFrame_ = true;
    sourceOpen_ = -1;
    if (!sourceQueries_ || sourcePending_[nextSource_]) return;
    sourceOpen_ = int(nextSource_);
    gpu_->resetQueries(frame.cmd, sourceQueries_, nextSource_ * 2, 2);
    vkCmdWriteTimestamp2(frame.cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, sourceQueries_, nextSource_ * 2);
}

void FgPlayback::endSourceTiming(const gfx::CommandFrame& frame)
{
    if (sourceOpen_ < 0) return;
    const uint32_t q = uint32_t(sourceOpen_);
    vkCmdWriteTimestamp2(frame.cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, sourceQueries_, q * 2 + 1);
    sourcePending_[q] = true;
    nextSource_ = (q + 1) % kSourceSlots;
    sourceOpen_ = -1;
}

void FgPlayback::readSourceTimes()
{
    if (!sourceQueries_) return;
    for (uint32_t k = 0; k < kSourceSlots; ++k) {
        if (!sourcePending_[k]) continue;
        uint64_t stamps[2] = {};
        if (vkGetQueryPoolResults(gpu_->device(), sourceQueries_, k * 2, 2, sizeof(stamps), stamps, 8, VK_QUERY_RESULT_64_BIT) != VK_SUCCESS)
            continue;   // not complete yet
        sourcePending_[k] = false;
        const double ms = std::clamp(double(stamps[1] - stamps[0]) * timestampNs_ * 1e-6, 0.0, 100.0);
        if (sourceMs_ <= 0) {
            sourceMs_ = ms;
            sourceDev_ = 0.1 * ms;
        } else {
            sourceDev_ = 0.9 * sourceDev_ + 0.1 * std::abs(ms - sourceMs_);
            sourceMs_ = 0.9 * sourceMs_ + 0.1 * ms;
        }
    }
}

double FgPlayback::averageBudgetMs() const
{
    // Frames that ingest a source picture lose its GPU time; spread over the refreshes per
    // source picture.
    const double share = gapMs_ > 0 ? std::min(1.0, refreshMs_ / gapMs_) : 1.0;
    return std::max(1.0, budgetMs_ - sourceMs_ * share);
}

double FgPlayback::jobCost(const Job& job, size_t fromStep) const
{
    const auto& steps = const_cast<fg::FrameInterpolator&>(interpolator_).network().plan().steps;
    const fg::EncoderReuse reuse = job.started ? job.reuse : interpolator_.predictReuse(job.earlier, job.later);
    double total = 0;
    for (size_t i = fromStep; i < steps.size(); ++i) total += stepCost(i, reuse);
    return total;
}

void FgPlayback::destroy()
{
    if (!gpu_) return;
    if (chunkQueries_) vkDestroyQueryPool(gpu_->device(), chunkQueries_, nullptr);
    chunkQueries_ = VK_NULL_HANDLE;
    if (sourceQueries_) vkDestroyQueryPool(gpu_->device(), sourceQueries_, nullptr);
    sourceQueries_ = VK_NULL_HANDLE;
    reset();
    gpu_->waitIdle();
    interpolator_.shutdown();
    for (auto& image : outputs_) gpu_->destroyImage(image);
    outputs_.clear();
    outputBusy_.clear();
    for (auto& b : results_) gpu_->destroyBuffer(b);
    results_.clear();
    resultState_.clear();
    gpu_->destroyImage(realPicture_);
    shown_ = nullptr;
    shownImage_ = -1;
    gpu_ = nullptr;
}

bool FgPlayback::setMultiplier(uint32_t multiplier, std::string& error)
{
    if (multiplier != 1 && multiplier != 2 && multiplier != 3) {
        error = "frame generation multiplier must be 1, 2 or 3";
        return false;
    }
    if (multiplier == multiplier_) return true;
    std::filesystem::path model;
    if (multiplier > 1) {
        model = fg::locateRifeModel(multiplier > 2 ? "rife_v4.22_lite.onnx" : "rife_v4.26.onnx");
        if (model.empty()) {
            error = "RIFE model not found (see docs/LINUX.md, Frame generation)";
            return false;
        }
    }
    reset();
    forgetShown();
    if (model != model_ && gpu_) {
        gpu_->waitIdle();
        interpolator_.shutdown();
    }
    multiplier_ = multiplier;
    model_ = model;
    log::info(kComponent, multiplier > 1 ? std::format("frame generation {}X ({})", multiplier, model.filename().string())
                                         : std::string("frame generation off"));
    return true;
}

bool FgPlayback::ensure(uint32_t width, uint32_t height, std::string& error)
{
    const float scale = scale_ > 0 ? scale_ : height > 720 ? 0.5f : 1.0f;
    if (interpolator_.ready() && interpolator_.width() == width && interpolator_.height() == height && interpolator_.scale() == scale &&
        outputs_.size() >= (kAhead + 1) * (multiplier_ - 1) + 2)
        return true;
    reset();
    gpu_->waitIdle();
    interpolator_.shutdown();
    for (auto& image : outputs_) gpu_->destroyImage(image);
    gpu_->destroyImage(realPicture_);
    shown_ = nullptr;
    shownImage_ = -1;
    fg::InterpolatorConfig config;
    config.model = model_;
    config.width = width;
    config.height = height;
    config.scale = scale;
    config.borderRepair = edgeRepair_;
    if (!interpolator_.initialize(*gpu_, shaderDir_, config, error)) return false;
    // In-between pictures of kAhead + 1 pairs (live), plus the shown one, plus one being written.
    outputs_.assign((kAhead + 1) * (multiplier_ - 1) + 2, gfx::Image{});
    outputBusy_.assign(outputs_.size(), false);
    const VkImageUsageFlags usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    for (auto& image : outputs_)
        if (!gpu_->createImage2D(width, height, VK_FORMAT_R16G16B16A16_SFLOAT, usage, image, "fg-generated")) {
            error = "frame generation images";
            return false;
        }
    if (!gpu_->createImage2D(width, height, VK_FORMAT_R16G16B16A16_SFLOAT, usage, realPicture_, "fg-source")) {
        error = "frame generation images";
        return false;
    }
    for (auto& b : results_) gpu_->destroyBuffer(b);
    results_.assign(async_ ? kResults : 0, gfx::Buffer{});
    resultState_.assign(results_.size(), 0);
    for (auto& b : results_)
        if (!gpu_->createBuffer(interpolator_.outputBytes(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                false, b, "fg-result")) {
            error = "frame generation buffers";
            return false;
        }
    needKnown_ = false;
    lagMs_ = 0;
    // Until the first run is measured: the plan's work, scaled to about 26 ms for
    // 46 GMAC + 240 MB of fp16 traffic (rife_v4.26 at 1920x1088, RX 7700).
    const auto& steps = interpolator_.network().plan().steps;
    stepMs_.resize(steps.size());
    for (size_t i = 0; i < steps.size(); ++i)
        stepMs_[i] = double(steps[i].macs) / 2.5e9 + double(steps[i].out.count()) * 6.0 / 4.0e8 + 0.01;
    profiling_ = measured_ = false;
    return true;
}

void FgPlayback::waitAsyncJobs()
{
    uint64_t last = 0;
    for (const auto& j : jobs_)
        if (j.submitted) last = std::max(last, j.value);
    if (last) gpu_->waitAsync(last);
    inFlight_ = 0;
    std::fill(resultState_.begin(), resultState_.end(), 0);
}

void FgPlayback::reset()
{
    if (async_ && gpu_) waitAsyncJobs();
    entries_.clear();
    jobs_.clear();
    for (size_t i = 0; i < outputBusy_.size(); ++i) outputBusy_[i] = int(i) == shownImage_;
    lastSlot_ = -1;
    lastShownClock_ = lastShownTime_ = -1e18;
    interpolator_.reset();
}

void FgPlayback::forgetShown()
{
    if (shownImage_ >= 0 && size_t(shownImage_) < outputBusy_.size()) outputBusy_[size_t(shownImage_)] = false;
    shown_ = nullptr;
    shownImage_ = -1;
}

int FgPlayback::takeImage()
{
    for (size_t i = 0; i < outputBusy_.size(); ++i)
        if (!outputBusy_[i]) {
            outputBusy_[i] = true;
            return int(i);
        }
    return -1;
}

void FgPlayback::releaseImage(int index)
{
    if (index >= 0 && index != shownImage_ && size_t(index) < outputBusy_.size()) outputBusy_[size_t(index)] = false;
}

double FgPlayback::pictureWallMs() const
{
    if (async_) return lagMs_;
    if (!measured_) return 0.0;
    // Consecutive pairs (the steady state) re-encode one picture when the plan allows it.
    const fg::EncoderReuse reuse = const_cast<fg::FrameInterpolator&>(interpolator_).network().encoderReusable()
        ? fg::EncoderReuse::Shift : fg::EncoderReuse::None;
    double total = 0;
    for (size_t i = 0; i < stepMs_.size(); ++i) total += stepCost(i, reuse);
    return total * (refreshMs_ / averageBudgetMs());
}

double FgPlayback::stepCost(size_t step) const { return (step < stepMs_.size() ? stepMs_[step] : 0.3) * factor_; }

double FgPlayback::stepCost(size_t step, fg::EncoderReuse reuse) const
{
    const auto& steps = const_cast<fg::FrameInterpolator&>(interpolator_).network().plan().steps;
    double c = stepCost(step);
    if (step < steps.size() && steps[step].encoder)
        c *= reuse == fg::EncoderReuse::Same ? 0.0 : reuse == fg::EncoderReuse::Shift ? 0.5 : 1.0;
    return c;
}

void FgPlayback::setRefresh(double hz, double reserveMs)
{
    refreshMs_ = hz > 1 ? 1000.0 / hz : 1000.0 / 60.0;
    budgetMs_ = std::clamp(refreshMs_ - reserveMs, 2.0, 14.0);
}

void FgPlayback::dropEntry(uint64_t id)
{
    for (auto it = entries_.begin(); it != entries_.end(); ++it)
        if (it->id == id) {
            releaseImage(it->image);
            entries_.erase(it);
            ++stats_.late;
            return;
        }
}

bool FgPlayback::wantsSource(bool live) const
{
    if (!enabled()) return false;
    uint32_t ahead = 0;
    for (const auto& e : entries_) ahead += e.real ? 1 : 0;
    // Live: the display delay already bounds how many pictures wait; one more than a file keeps
    // a frame that arrives early from waiting in the queue (it would then be late).
    return ahead < (live ? kAhead + 1 : kAhead);
}

bool FgPlayback::addSource(const gfx::CommandFrame& frame, const gfx::Image& picture, double pts, bool discontinuity, std::string& error)
{
    if (!ensure(picture.width, picture.height, error)) return false;
    if (discontinuity) reset();
    if (async_) {
        // The slot about to be overwritten must not be read by a run still queued or running.
        const int next = interpolator_.nextSlot();
        uint64_t wait = 0;
        for (auto it = jobs_.begin(); it != jobs_.end();) {
            if (it->earlier != next && it->later != next) { ++it; continue; }
            if (it->submitted) { wait = std::max(wait, it->value); ++it; continue; }
            dropEntry(it->entry);
            it = jobs_.erase(it);
        }
        if (wait && gpu_->asyncCompletedValue() < wait) gpu_->waitAsync(wait);
    }
    const int slot = interpolator_.push(frame, picture);
    if (slot < 0) {
        error = "frame generation: pack failed";
        return false;
    }
    const double gap = pts - lastPts_;
    if (lastSlot_ >= 0 && gap > 1e-4 && gap < 0.5) gapMs_ = gapMs_ <= 0 ? gap * 1000.0 : 0.9 * gapMs_ + 0.1 * gap * 1000.0;
    // Pairs farther apart than half a second (a jump the player did not flag) are not interpolated.
    if (lastSlot_ >= 0 && gap > 1e-4 && gap < 0.5) {
        // At most one picture per display refresh: pictures the display cannot show are not
        // computed (30 fps at 3X on 60 Hz: the middle one only; 60 fps on 60 Hz: none).
        const uint32_t fit = uint32_t(std::clamp(std::floor(gap * 1000.0 / refreshMs_ + 0.25), 1.0, double(multiplier_)));
        effective_ = fit;
        for (uint32_t j = 1; j < fit; ++j) {
            const int image = takeImage();
            if (image < 0) break;
            Entry e;
            e.time = lastPts_ + gap * double(j) / double(fit);
            e.real = false;
            e.image = image;
            e.ready = false;
            e.id = nextId_++;
            Job job;
            job.earlier = lastSlot_;
            job.later = slot;
            job.t = float(j) / float(fit);
            job.image = image;
            job.entry = e.id;
            job.time = e.time;
            entries_.push_back(e);
            jobs_.push_back(job);
        }
    }
    Entry real;
    real.time = pts;
    real.slot = slot;
    real.id = nextId_++;
    entries_.push_back(real);
    lastSlot_ = slot;
    lastPts_ = pts;
    return true;
}

double FgPlayback::requiredDelaySeconds() const
{
    return needKnown_ ? std::max(0.0, needMean_ + 3.0 * needDev_ + (async_ ? 0.001 : 0.002)) : 0.0;
}

void FgPlayback::addNeed(double need)
{
    if (!needKnown_) {
        needMean_ = need;
        needDev_ = 0.002;
        needKnown_ = true;
    } else {
        needDev_ = 0.95 * needDev_ + 0.05 * std::abs(need - needMean_);
        needMean_ = 0.95 * needMean_ + 0.05 * need;
    }
}

bool FgPlayback::workAsync(const gfx::CommandFrame& frame, double mediaNow, double delay)
{
    // Results of runs that completed: into their pictures, in submission order. The graphics
    // queue first waits on the async timeline (already reached, so no stall) so that this
    // frame, submitted after it, sees the compute queue's writes.
    const uint64_t completed = gpu_->asyncCompletedValue();
    uint64_t newest = 0;
    for (const auto& j : jobs_)
        if (j.submitted && j.value <= completed) newest = std::max(newest, j.value);
    if (newest && !gpu_->waitAsyncOnGraphics(newest)) return false;
    while (!jobs_.empty() && jobs_.front().submitted && jobs_.front().value <= completed) {
        const Job job = jobs_.front();
        jobs_.pop_front();
        --inFlight_;
        lagMs_ = lagMs_ <= 0 ? (mediaNow - job.submitClock) * 1000.0 : 0.9 * lagMs_ + 0.1 * (mediaNow - job.submitClock) * 1000.0;
        resultState_[size_t(job.result)] = 2;   // free once this frame is submitted
        // How far behind its picture's time it became ready, counting the display delay: the
        // delay that would have shown it in time (every run, also those that came too late).
        addNeed(mediaNow + delay - job.time);
        for (auto& e : entries_)
            if (e.id == job.entry) {
                if (!interpolator_.finishFrom(frame, job.earlier, job.later, job.t, results_[size_t(job.result)].buffer, outputs_[size_t(job.image)]))
                    return false;
                e.ready = true;
            }
    }
    return true;
}

void FgPlayback::afterSubmit(double mediaNow)
{
    if (!async_ || !gpu_ || !interpolator_.ready()) return;
    uint64_t graphics = 0;
    if (!gpu_->signalGraphics(graphics)) return;
    for (auto& state : resultState_)
        if (state == 2) state = 0;
    // Two runs queued at most: a third would only finish later than the pictures it is for.
    for (auto it = jobs_.begin(); it != jobs_.end() && inFlight_ < 2;) {
        if (it->submitted) { ++it; continue; }
        double due = -1;
        for (const auto& e : entries_)
            if (e.id == it->entry) due = e.time;
        const double expected = (lagMs_ > 0 ? lagMs_ : pictureWallMs() > 0 ? pictureWallMs() : 12.0) / 1000.0;
        if (due < 0 || mediaNow + expected * 0.8 > due) {
            if (due >= 0) dropEntry(it->entry);
            it = jobs_.erase(it);
            continue;
        }
        int result = -1;
        for (size_t r = 0; r < resultState_.size(); ++r)
            if (resultState_[r] == 0) { result = int(r); break; }
        if (result < 0) break;
        gfx::CommandFrame compute;
        uint64_t value = 0;
        if (!gpu_->beginAsyncFrame(compute) ||
            !interpolator_.recordJob(compute, it->earlier, it->later, it->t, results_[size_t(result)].buffer) ||
            !gpu_->submitAsync(compute, graphics, value)) {
            log::error(kComponent, "async frame generation submission failed; back to the frame's command buffer");
            // Runs already submitted still use the network's buffers: wait for them, then drop
            // the schedule (its jobs are marked started) and anything the lost recording carried
            // (the constant upload, encoder features).
            reset();
            interpolator_.network().forgetUploads();
            interpolator_.abandon();
            async_ = false;
            return;
        }
        resultState_[size_t(result)] = 1;
        it->submitted = true;
        it->started = true;
        it->value = value;
        it->result = result;
        it->submitClock = mediaNow;
        ++inFlight_;
        ++it;
    }
}

bool FgPlayback::work(const gfx::CommandFrame& frame, double mediaNow, double delay)
{
    if (async_) return workAsync(frame, mediaNow, delay);
    auto& net = interpolator_.network();
    if (profiling_ && !measured_) {
        std::vector<double> ms;
        if (net.pollStepTimings(ms) && ms.size() == stepMs_.size()) {
            stepMs_ = ms;
            measured_ = true;
            net.setProfiling(false);
            log::info(kComponent, std::format("{} measured {:.2f} ms per picture; budget {:.1f} ms per frame",
                interpolator_.modelName(), std::accumulate(ms.begin(), ms.end(), 0.0), budgetMs_));
        }
    }
    readChunkTimes();
    readSourceTimes();
    // A frame that ingested a source picture already spent its GPU time on it.
    double spent = sourceThisFrame_ ? sourceMs_ + 2.0 * sourceDev_ : 0.0;
    double network = 0;   // network work recorded in this frame
    sourceThisFrame_ = false;
    while (!jobs_.empty()) {
        Job& job = jobs_.front();
        const size_t count = net.stepCount();
        if (!job.started) {
            if (profiling_) {
                // When this job's picture can be shown: the steps fill what is left of this
                // frame, then the average room of the following ones; it is ready in the
                // recording of the frame that runs its last step, so whole refreshes from now
                // (present() runs after work() in the same frame).
                const double total = jobCost(job, 0);
                const double room = std::max(0.0, budgetMs_ - spent);
                const double frames = total <= room ? 0.0 : std::ceil((total - room) / averageBudgetMs());
                const double wallSeconds = frames * refreshMs_ / 1000.0;
                double due = 1e18;
                for (const auto& e : entries_)
                    if (e.id == job.entry) due = e.time;
                // The display delay this picture needs (live): how far behind its source time it
                // can be shown. Every job counts, also a rejected one, so a delay set too low
                // rises again.
                if (due < 1e17) addNeed(mediaNow + wallSeconds + delay - due);
                if (mediaNow + wallSeconds > due) {
                    // Rejected jobs give no timings, so an estimate taken while the GPU was idle and
                    // clocked down would never be corrected (nothing runs, the clocks stay down):
                    // lower it until a job fits and is measured again.
                    // Only after a streak (about half a second with nothing admitted): lowering it
                    // on every rejection admits jobs that then finish late and are thrown away.
                    if (++rejectStreak_ >= 30 && due > mediaNow) factor_ = std::max(0.3, factor_ * 0.95);
                    if (rejectStreak_ == 30)
                        log::warn(kComponent, std::format("pictures rejected as late: {:.1f} ms needed, {:.1f} ms left",
                            wallSeconds * 1000.0, (due - mediaNow) * 1000.0));
                    dropEntry(job.entry);
                    jobs_.pop_front();
                    continue;
                }
                rejectStreak_ = 0;
            }
            job.reuse = interpolator_.predictReuse(job.earlier, job.later);
            if (!interpolator_.beginGenerate(frame, job.earlier, job.later, job.t)) return false;
            job.started = true;
            job.step = 0;
            if (!profiling_) {
                // First run: all steps in this frame with GPU timestamps (one longer frame, once).
                net.setProfiling(true);
                if (!net.record(frame)) return false;
                job.step = count;
                profiling_ = true;
                spent = network = budgetMs_;
            }
        }
        if (job.step < count) {
            // At least one step per frame (unless the source work took half of it already: a
            // step longer than the budget would otherwise never run), then as many as fit.
            size_t end = job.step;
            while (end < count) {
                const double cost = stepCost(end, job.reuse);
                if (spent + cost > budgetMs_ && (network > 0 || spent >= 0.5 * budgetMs_)) break;
                spent += cost;
                network += cost;
                ++end;
            }
            if (end == job.step) break;   // budget used up
            const uint32_t q = nextChunk_;
            const bool timed = chunkQueries_ && !chunkPending_[q] && measured_;
            if (timed) {
                gpu_->resetQueries(frame.cmd, chunkQueries_, q * 2, 2);
                vkCmdWriteTimestamp2(frame.cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, chunkQueries_, q * 2);
            }
            if (!net.recordSteps(frame, job.step, end)) return false;
            if (timed) {
                vkCmdWriteTimestamp2(frame.cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, chunkQueries_, q * 2 + 1);
                double estimate = 0;
                for (size_t i = job.step; i < end; ++i) estimate += stepCost(i, job.reuse) / factor_;
                chunkEstimate_[q] = estimate;
                chunkPending_[q] = true;
                nextChunk_ = (q + 1) % kChunkSlots;
            }
            job.step = end;
        }
        if (job.step < count) break;
        if (!interpolator_.finishGenerate(frame, job.later, outputs_[size_t(job.image)])) return false;
        for (auto& e : entries_)
            if (e.id == job.entry) e.ready = true;
        addNeed(mediaNow + delay - job.time);   // when it really became ready
        jobs_.pop_front();
        if (spent >= budgetMs_) break;
    }
    return true;
}

gfx::Image* FgPlayback::present(const gfx::CommandFrame& frame, double mediaNow, double& pts)
{
    // The newest due entry that is ready; older due entries are passed over.
    int chosen = -1;
    for (size_t i = 0; i < entries_.size() && entries_[i].time <= mediaNow; ++i)
        if (entries_[i].ready) chosen = int(i);
    if (chosen < 0) return nullptr;
    // Even cadence: pictures due every `hold` refreshes (2 for 2X of 30 fps on 120 Hz) whose
    // times sit near a refresh boundary would otherwise go up alternately one refresh early and
    // one late (held 1, 3, 1, 3 refreshes) as the clock and the delay move by a fraction of a
    // millisecond. Keep each picture up at least its spacing from the shown one, in refreshes,
    // minus 1/2. The spacing is the pair's own (not an average), so a frame-rate change applies
    // from the first picture at the new rate.
    const double refresh = refreshMs_ / 1000.0;
    // Only for the picture right after the shown one: when later ones are due too, it is late.
    const double hold = refresh > 0 && chosen == 0 ? (entries_.front().time - lastShownTime_) / refresh : 0.0;
    // (Pictures more than 150 ms apart: a gap after a stall or seek, not a cadence.)
    if (hold >= 1.5 && hold * refresh < 0.15 && mediaNow - lastShownClock_ < (std::floor(hold + 0.25) - 0.5) * refresh)
        return nullptr;
    for (int i = 0; i < chosen; ++i) {
        const Entry& e = entries_.front();
        if (!e.real) {
            if (!e.ready) {
                ++stats_.late;
                if (async_) {
                    // A submitted run completes anyway (its result is then thrown away).
                    std::erase_if(jobs_, [&](const Job& j) { return j.entry == e.id && !j.submitted; });
                } else {
                    const size_t before = jobs_.size();
                    const bool running = !jobs_.empty() && jobs_.front().entry == e.id && jobs_.front().started;
                    std::erase_if(jobs_, [&](const Job& j) { return j.entry == e.id; });
                    if (running && jobs_.size() < before) interpolator_.abandon();
                }
            }
            releaseImage(e.image);
        }
        entries_.pop_front();
    }
    const Entry e = entries_.front();
    entries_.pop_front();
    const int previous = shownImage_;
    if (e.real) {
        if (!interpolator_.slotPicture(frame, e.slot, realPicture_)) return nullptr;
        shown_ = &realPicture_;
        shownImage_ = -1;
    } else {
        shown_ = &outputs_[size_t(e.image)];
        shownImage_ = e.image;
        ++stats_.generated;
    }
    if (previous >= 0 && previous != shownImage_) outputBusy_[size_t(previous)] = false;
    lastShownClock_ = mediaNow;
    lastShownTime_ = e.time;
    pts = e.time;
    return shown_;
}

} // namespace veyra::lnx::app
