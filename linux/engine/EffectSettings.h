#pragma once

// What the Linux effect chain runs. The per-effect settings are the shared
// Windows structs (engine/*Settings.h), so value ranges, defaults and
// validation are identical on both platforms.

#include "veyra/engine/AntiAliasSettings.h"
#include "veyra/engine/BeautySettings.h"
#include "veyra/engine/ColorSettings.h"
#include "veyra/engine/VideoDenoiseSettings.h"

#include <cstdint>
#include <string>

namespace veyra::lnx::engine {

enum class Upscaler : uint8_t {
    Bilinear = 0, // present blit only
    Nis = 1,      // NVIDIA Image Scaling (scale + sharpen) to the window rectangle
};

struct EffectSettings {
    bool denoiseEnabled = false;
    veyra::engine::VideoDenoiseSettings denoise;
    veyra::engine::ColorSettings color;
    veyra::engine::AntiAliasSettings antiAlias;
    // Beauty (face restore + skin smoothing) after the colour grade, at source size.
    veyra::engine::BeautySettings beauty;
    veyra::engine::BeautyDetection beautyDetection;
    Upscaler upscaler = Upscaler::Bilinear;
    float nisSharpness = 0.25f; // NIS sharpness 0..1 (Windows default 0.25)

    bool operator==(const EffectSettings&) const = default;

    std::string validate() const
    {
        if (!denoise.valid()) return "denoise strength out of range";
        if (auto e = color.validate(); !e.empty()) return e;
        if (auto e = antiAlias.validate(); !e.empty()) return e;
        if (auto e = beauty.validate(); !e.empty()) return e;
        if (auto e = beautyDetection.validate(); !e.empty()) return e;
        if (antiAlias.usesDlaa()) return "DLAA needs NVIDIA NGX, not available on Linux";
        if (upscaler != Upscaler::Bilinear && upscaler != Upscaler::Nis) return "invalid upscaler";
        if (!(nisSharpness >= 0.0f && nisSharpness <= 1.0f)) return "NIS sharpness out of range";
        return {};
    }
};

} // namespace veyra::lnx::engine
