#pragma once

// Video export with the effect chain applied (the Linux counterpart of the
// Windows VideoExportJob): decode -> YUV ingest -> effects -> [frame
// generation: RIFE pictures between consecutive frames] -> sRGB encode ->
// RgbToNv12 on the GPU -> readback (export only; never on the playback path)
// -> libavcodec encoder -> mux. Audio is stream-copied when the container
// accepts the codec. Up to kSlots frames are in flight so the GPU, the copy
// and the encoder overlap; every queue is bounded.

#include "engine/EffectSettings.h"

#include <atomic>
#include <functional>
#include <string>

namespace veyra::lnx::app {

struct ExportOptions {
    std::string input;
    std::string output;
    std::string encoder;        // empty: av1_vaapi, libsvtav1, libopenh264, libvpx-vp9, ffv1 (first that opens)
    int quality = -1;           // encoder CRF/QP; -1: per-encoder default
    uint32_t width = 0, height = 0; // 0: source size (rounded down to even)
    std::string shaderDir;
    bool validation = false;
    bool audio = true;
    engine::EffectSettings effects;
    // Frame generation (RIFE): 2 or 3 pictures per source frame; 1 = off. The output frame
    // rate is the source rate times this. fgModel: a model file, or empty for the default
    // of the multiplier (rife_v4.26 for 2X, rife_v4.22_lite for 3X, like Windows).
    uint32_t fgMultiplier = 1;
    std::string fgModel;
    bool fgEdgeRepair = false;  // fg/BorderGuard on generated pictures
    float fgScale = 1.0f;       // RIFE flow scale: 1 (best), 0.5 (about 2x faster), 0.25
    std::function<void(double fraction, double fps)> progress; // called about once per second
    const std::atomic<bool>* cancel = nullptr;
};

// Returns true on success; `error` says why not. A cancelled export removes
// nothing and reports "cancelled" (the partial file stays, like Windows).
bool runExport(const ExportOptions& options, std::string& error);

} // namespace veyra::lnx::app
