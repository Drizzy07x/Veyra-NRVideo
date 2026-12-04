#pragma once

// Persists the Linux effect settings in ~/.config/Veyra/veyra-linux.conf
// (QSettings INI). Only the fields the Linux UI edits are stored; everything
// else keeps the shared struct defaults.

#include "engine/EffectSettings.h"

namespace veyra::lnx::app {

engine::EffectSettings loadEffectSettings();
void saveEffectSettings(const engine::EffectSettings& settings);

// Frame generation choice for playback (and the panel's export): multiplier 1 (off), 2 or 3;
// scale 0 (automatic), 1, 0.5 or 0.25.
struct FgSettings {
    uint32_t multiplier = 1;
    float scale = 0.0f;
    bool edgeRepair = false;   // fg/edgeRepair (edit the file): fg/BorderGuard, off by default
};
FgSettings loadFgSettings();
void saveFgSettings(const FgSettings& settings);

} // namespace veyra::lnx::app
