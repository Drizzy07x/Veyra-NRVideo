#pragma once

// Persists the Linux effect settings in ~/.config/Veyra/veyra-linux.conf
// (QSettings INI). Only the fields the Linux UI edits are stored; everything
// else keeps the shared struct defaults.

#include "engine/EffectSettings.h"

namespace veyra::lnx::app {

engine::EffectSettings loadEffectSettings();
void saveEffectSettings(const engine::EffectSettings& settings);

} // namespace veyra::lnx::app
