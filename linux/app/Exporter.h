#pragma once

// Video export with the effect chain applied (the Linux counterpart of the
// Windows VideoExportJob): decode -> YUV ingest -> effects -> sRGB encode ->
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
    std::function<void(double fraction, double fps)> progress; // called about once per second
    const std::atomic<bool>* cancel = nullptr;
};

// Returns true on success; `error` says why not. A cancelled export removes
// nothing and reports "cancelled" (the partial file stays, like Windows).
bool runExport(const ExportOptions& options, std::string& error);

} // namespace veyra::lnx::app
