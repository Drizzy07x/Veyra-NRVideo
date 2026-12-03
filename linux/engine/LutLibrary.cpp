#include "engine/LutLibrary.h"

#include <cstdlib>

namespace veyra::lnx::engine {

std::filesystem::path dataDirectory()
{
    if (const char* v = std::getenv("VEYRA_DATA_DIR"); v && *v) return std::filesystem::path(v);
    if (const char* v = std::getenv("XDG_DATA_HOME"); v && *v && std::filesystem::path(v).is_absolute())
        return std::filesystem::path(v) / "Veyra";
    if (const char* home = std::getenv("HOME"); home && *home)
        return std::filesystem::path(home) / ".local" / "share" / "Veyra";
    return std::filesystem::path("veyra-data");
}

veyra::engine::ColorLutStore lutStore() { return veyra::engine::ColorLutStore(dataDirectory()); }

EffectChain::LutResolver lutResolver()
{
    return [store = lutStore()](const std::wstring& name, veyra::engine::ColorLutData& out) {
        return store.resolve(name, out);
    };
}

} // namespace veyra::lnx::engine
