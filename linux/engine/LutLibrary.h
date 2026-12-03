#pragma once

// Where the Linux build keeps imported .cube files: the shared ColorLutStore
// rooted at the user data directory, so playback and export resolve the same
// names (the Windows runtime_local/luts rule).

#include "engine/EffectChain.h"
#include "veyra/engine/ColorLut.h"

#include <filesystem>

namespace veyra::lnx::engine {

// $VEYRA_DATA_DIR, else $XDG_DATA_HOME/Veyra, else ~/.local/share/Veyra.
std::filesystem::path dataDirectory();
veyra::engine::ColorLutStore lutStore();
EffectChain::LutResolver lutResolver();

} // namespace veyra::lnx::engine
