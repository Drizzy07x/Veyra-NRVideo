// SPDX-License-Identifier: GPL-3.0-only
#include "app/FgPlayback.h"

#include "common/Log.h"

#include <algorithm>
#include <cmath>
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
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(gpu.physicalDevice(), &props);
    timestampNs_ = props.limits.timestampPeriod;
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

double FgPlayback::jobCost(const Job& job, size_t fromStep) const
{
    const auto& steps = const_cast<fg::FrameInterpolator&>(interpolator_).network().plan().steps;
    const fg::EncoderReuse reuse = job.started ? fg::EncoderReuse::None : interpolator_.predictReuse(job.earlier, job.later);
    double total = 0;
    for (size_t i = fromStep; i < steps.size(); ++i) {
        double c = stepCost(i);
        if (steps[i].encoder) c *= reuse == fg::EncoderReuse::Same ? 0.0 : reuse == fg::EncoderReuse::Shift ? 0.5 : 1.0;
        total += c;
    }
    return total;
}

void FgPlayback::destroy()
{
    if (!gpu_) return;
    if (chunkQueries_) vkDestroyQueryPool(gpu_->device(), chunkQueries_, nullptr);
    chunkQueries_ = VK_NULL_HANDLE;
    reset();
    gpu_->waitIdle();
    interpolator_.shutdown();
    for (auto& image : outputs_) gpu_->destroyImage(image);
    outputs_.clear();
    outputBusy_.clear();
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
    // Until the first run is measured: the plan's work, scaled to about 26 ms for
    // 46 GMAC + 240 MB of fp16 traffic (rife_v4.26 at 1920x1088, RX 7700).
    const auto& steps = interpolator_.network().plan().steps;
    stepMs_.resize(steps.size());
    for (size_t i = 0; i < steps.size(); ++i)
        stepMs_[i] = double(steps[i].macs) / 2.5e9 + double(steps[i].out.count()) * 6.0 / 4.0e8 + 0.01;
    profiling_ = measured_ = false;
    return true;
}

void FgPlayback::reset()
{
    entries_.clear();
    jobs_.clear();
    for (size_t i = 0; i < outputBusy_.size(); ++i) outputBusy_[i] = int(i) == shownImage_;
    lastSlot_ = -1;
    interpolator_.reset();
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
    if (!measured_) return 0.0;
    double total = 0;
    for (size_t i = 0; i < stepMs_.size(); ++i) total += stepCost(i);
    return total * (refreshMs_ / budgetMs_);
}

double FgPlayback::stepCost(size_t step) const { return (step < stepMs_.size() ? stepMs_[step] : 0.3) * factor_; }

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
    const int slot = interpolator_.push(frame, picture);
    if (slot < 0) {
        error = "frame generation: pack failed";
        return false;
    }
    const double gap = pts - lastPts_;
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

bool FgPlayback::work(const gfx::CommandFrame& frame, double mediaNow)
{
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
    double spent = 0;
    while (!jobs_.empty()) {
        Job& job = jobs_.front();
        const size_t count = net.stepCount();
        if (!job.started) {
            if (profiling_) {
                // Wall time this job needs: its GPU time at budgetMs_ per refresh.
                const double total = jobCost(job, 0);
                const double wallSeconds = (total + spent) * (refreshMs_ / budgetMs_) / 1000.0;
                double due = 1e18;
                for (const auto& e : entries_)
                    if (e.id == job.entry) due = e.time;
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
            if (!interpolator_.beginGenerate(frame, job.earlier, job.later, job.t)) return false;
            job.started = true;
            job.step = 0;
            if (!profiling_) {
                // First run: all steps in this frame with GPU timestamps (one longer frame, once).
                net.setProfiling(true);
                if (!net.record(frame)) return false;
                job.step = count;
                profiling_ = true;
                spent = budgetMs_;
            }
        }
        if (job.step < count) {
            // At least one step per frame, then as many as fit the budget.
            size_t end = job.step;
            while (end < count) {
                const double cost = stepCost(end);
                if (spent > 0 && spent + cost > budgetMs_) break;
                spent += cost;
                ++end;
            }
            if (end == job.step) break;   // budget used up
            const uint32_t q = nextChunk_;
            const bool timed = chunkQueries_ && !chunkPending_[q] && measured_;
            if (timed) {
                vkCmdResetQueryPool(frame.cmd, chunkQueries_, q * 2, 2);
                vkCmdWriteTimestamp2(frame.cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, chunkQueries_, q * 2);
            }
            if (!net.recordSteps(frame, job.step, end)) return false;
            if (timed) {
                vkCmdWriteTimestamp2(frame.cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, chunkQueries_, q * 2 + 1);
                double estimate = 0;
                for (size_t i = job.step; i < end; ++i) estimate += stepCost(i) / factor_;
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
    for (int i = 0; i < chosen; ++i) {
        const Entry& e = entries_.front();
        if (!e.real) {
            if (!e.ready) {
                ++stats_.late;
                const size_t before = jobs_.size();
                const bool running = !jobs_.empty() && jobs_.front().entry == e.id && jobs_.front().started;
                std::erase_if(jobs_, [&](const Job& j) { return j.entry == e.id; });
                if (running && jobs_.size() < before) interpolator_.abandon();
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
    pts = e.time;
    return shown_;
}

} // namespace veyra::lnx::app
