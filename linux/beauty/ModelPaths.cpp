#include "beauty/ModelPaths.h"

#include "engine/LutLibrary.h"

#include <cstdlib>
#include <vector>

namespace veyra::lnx::beauty {

std::vector<std::filesystem::path> modelFolders()
{
    std::vector<std::filesystem::path> out;
    if (const char* v = std::getenv("VEYRA_MODEL_DIR"); v && *v) out.emplace_back(v);
    out.push_back(engine::dataDirectory() / "models");
    std::error_code ec;
    const auto exe = std::filesystem::read_symlink("/proc/self/exe", ec);
    if (!ec) out.push_back(exe.parent_path().parent_path() / "share" / "veyra" / "models");
#ifdef VEYRA_SOURCE_MODEL_DIR
    const std::filesystem::path dev(VEYRA_SOURCE_MODEL_DIR);
    out.push_back(dev);
    for (const auto& entry : std::filesystem::directory_iterator(dev, ec))
        if (entry.is_directory()) out.push_back(entry.path());
#endif
    return out;
}

namespace {

std::filesystem::path find(std::initializer_list<const char*> names)
{
    std::error_code ec;
    for (const auto& folder : modelFolders())
        for (const char* name : names)
            if (std::filesystem::is_regular_file(folder / name, ec)) return folder / name;
    return {};
}

} // namespace

std::filesystem::path locateFaceModel()
{
    return find({"face_detection_yunet_2023mar.onnx", "face_detection_yunet_2026may.onnx"});
}

std::filesystem::path locateFaceMeshModel() { return find({"face_landmark.tflite"}); }

} // namespace veyra::lnx::beauty
