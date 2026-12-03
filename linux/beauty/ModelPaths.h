#pragma once

// Where the Linux build finds the beauty model files. They are never part of
// the source tree (THIRD_PARTY_NOTICES.md: YuNet, MIT; MediaPipe face
// landmark, Apache-2.0). Searched in order:
//   $VEYRA_MODEL_DIR
//   <data dir>/models            (~/.local/share/Veyra/models, $VEYRA_DATA_DIR/models)
//   <prefix>/share/veyra/models  (installed next to the shaders)
//   deps/models/*                (development tree, where the build was configured)

#include <filesystem>
#include <vector>

namespace veyra::lnx::beauty {

std::filesystem::path locateFaceModel();     // face_detection_yunet_2023mar.onnx (or 2026may)
std::filesystem::path locateFaceMeshModel(); // face_landmark.tflite
std::vector<std::filesystem::path> modelFolders(); // the search order above

} // namespace veyra::lnx::beauty
