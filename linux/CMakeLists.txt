# Veyra on Linux.
#
#   linux/app  native player: FFmpeg decode -> Vulkan compute (the same HLSL
#              shaders as Windows, compiled to SPIR-V by DXC) -> Vulkan present
#   linux/obs  OBS video filter (unchanged; see docs/OBS_FILTER.md)
#
# Each part has its own switch so a machine with only libobs (the OBS CI job)
# or only the player dependencies can still configure. See docs/LINUX.md.

option(VEYRA_LINUX_APP "Build the native Linux player (Vulkan, Qt 6, FFmpeg, DXC)" ON)
option(VEYRA_LINUX_OBS_FILTER "Build the OBS filter module (needs libobs)" ON)

if(VEYRA_LINUX_OBS_FILTER)
  find_package(libobs QUIET)
  if(libobs_FOUND)
    add_subdirectory(obs)
  else()
    message(STATUS "Veyra Linux: libobs not found, OBS filter skipped "
      "(install the OBS development package, or pass -DVEYRA_LINUX_OBS_FILTER=OFF)")
  endif()
endif()

if(NOT VEYRA_LINUX_APP)
  return()
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# Strict ISO mode: GNU mode predefines the macro `linux`, which would rewrite
# any identifier of that name.
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Vulkan 1.3 REQUIRED)
find_package(Qt6 6.6 REQUIRED COMPONENTS Core Gui Qml Quick DBus)
find_package(PkgConfig REQUIRED)
pkg_check_modules(FFMPEG REQUIRED IMPORTED_TARGET
  libavformat libavcodec libavutil libswscale libswresample)
pkg_check_modules(PIPEWIRE REQUIRED IMPORTED_TARGET libpipewire-0.3)
find_package(Threads REQUIRED)

# ---------------------------------------------------------------------------
# HLSL -> SPIR-V. The shaders are the Windows sources, unmodified; DXC's SPIR-V
# backend gives the same front end (HLSL 2021) the Windows build uses.
# Untyped RWTexture2D<float4> keeps an Unknown storage format (the D3D12 UAV
# view supplies the format there), which needs shaderStorageImage*WithoutFormat.
# Register classes get disjoint binding ranges in descriptor set 0 so the
# Vulkan side can reflect them back to t/u/b/s slots:
#   b<n> -> n, t<n> -> 16+n, s<n> -> 48+n, u<n> -> 64+n
# ---------------------------------------------------------------------------
set(VEYRA_DXC "" CACHE FILEPATH "DXC executable (default: deps/dxc/bin/dxc, then PATH)")
if(NOT VEYRA_DXC)
  find_program(VEYRA_DXC_FOUND NAMES dxc
    HINTS "${PROJECT_SOURCE_DIR}/deps/dxc/bin" NO_CACHE)
  if(NOT VEYRA_DXC_FOUND)
    message(FATAL_ERROR
      "DXC not found. Unpack the official Linux release of "
      "microsoft/DirectXShaderCompiler into deps/dxc (see docs/LINUX.md) or "
      "pass -DVEYRA_DXC=/path/to/dxc, or configure with -DVEYRA_LINUX_APP=OFF.")
  endif()
  set(VEYRA_DXC "${VEYRA_DXC_FOUND}" CACHE FILEPATH "DXC executable" FORCE)
endif()
message(STATUS "Veyra Linux: DXC ${VEYRA_DXC}")

set(VEYRA_SHADER_SOURCE_DIR "${PROJECT_SOURCE_DIR}/shaders")
set(VEYRA_SPIRV_DIR "${CMAKE_BINARY_DIR}/shaders")
file(GLOB VEYRA_SHADER_INCLUDES "${VEYRA_SHADER_SOURCE_DIR}/*.hlsli")
set(VEYRA_SPIRV_OUTPUTS "")

# veyra_add_spirv_shader(<source> [OUTPUT <name>] [DEFINES A=1 B ...])
# Variants mirror the Windows veyra_add_compute_shader_variant() calls.
function(veyra_add_spirv_shader shader_name)
  cmake_parse_arguments(ARG "" "OUTPUT;PROFILE" "DEFINES;FLAGS" ${ARGN})
  set(profile cs_6_0)
  if(ARG_PROFILE)
    set(profile "${ARG_PROFILE}")
  endif()
  set(out_name "${shader_name}")
  if(ARG_OUTPUT)
    set(out_name "${ARG_OUTPUT}")
  endif()
  set(source "${VEYRA_SHADER_SOURCE_DIR}/${shader_name}.hlsl")
  set(output "${VEYRA_SPIRV_DIR}/${out_name}.spv")
  set(config_flags -O3)
  if(CMAKE_BUILD_TYPE STREQUAL "Debug")
    set(config_flags -Od -Zi)
  endif()
  set(defines "")
  foreach(define IN LISTS ARG_DEFINES)
    list(APPEND defines "-D${define}")
  endforeach()
  add_custom_command(
    OUTPUT "${output}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${VEYRA_SPIRV_DIR}"
    COMMAND "${VEYRA_DXC}" -spirv -fspv-target-env=vulkan1.3 -fspv-use-unknown-image-format -T ${profile} -E main ${ARG_FLAGS}
            -fvk-b-shift 0 0 -fvk-t-shift 16 0 -fvk-s-shift 48 0 -fvk-u-shift 64 0
            ${config_flags} ${defines} -I "${VEYRA_SHADER_SOURCE_DIR}"
            -Fo "${output}" "${source}"
    DEPENDS "${source}" ${VEYRA_SHADER_INCLUDES} ${VEYRA_SHADER_EXTRA_DEPENDS}
    COMMENT "dxc -spirv ${out_name}"
    VERBATIM)
  set(VEYRA_SPIRV_OUTPUTS ${VEYRA_SPIRV_OUTPUTS} "${output}" PARENT_SCOPE)
endfunction()

set(VEYRA_SHADER_EXTRA_DEPENDS
  "${PROJECT_SOURCE_DIR}/third_party/nis/NIS_Scaler.h")

# Shaders the Linux path dispatches today. Add a name here when a pass is ported.
foreach(shader IN ITEMS YuvToLinearRgb VideoDenoise ColorGradePass
    ColorDetailReduce ColorDetailBlur ColorDetailApply ScaleBlit RgbToNv12
    AaLuma AaSmaaEdges AaSmaaBlend AaTemporalResolve AaMlaaEdges AaMlaaCounts AaMlaaBlend)
  veyra_add_spirv_shader(${shader})
endforeach()
veyra_add_spirv_shader(AaFxaa OUTPUT AaFxaa3 DEFINES FXAA_PRESET=3)
veyra_add_spirv_shader(AaFxaa OUTPUT AaFxaa4 DEFINES FXAA_PRESET=4)
veyra_add_spirv_shader(AaFxaa OUTPUT AaFxaa5 DEFINES FXAA_PRESET=5)
veyra_add_spirv_shader(AaSmaaWeights OUTPUT AaSmaaWeightsLow DEFINES SMAA_PRESET_LOW)
veyra_add_spirv_shader(AaSmaaWeights OUTPUT AaSmaaWeightsMedium DEFINES SMAA_PRESET_MEDIUM)
veyra_add_spirv_shader(AaSmaaWeights OUTPUT AaSmaaWeightsHigh DEFINES SMAA_PRESET_HIGH)
veyra_add_spirv_shader(AaSmaaWeights OUTPUT AaSmaaWeightsUltra DEFINES SMAA_PRESET_ULTRA)
# NVIDIA Image Scaling, FP32 kernel (the Windows FP16 variant needs shaderFloat16).
veyra_add_spirv_shader(Nis OUTPUT NisSdr DEFINES NIS_HDR_MODE=0)
veyra_add_spirv_shader(Nis OUTPUT NisHdr DEFINES NIS_HDR_MODE=1)
# Beauty: face detector, face mesh, tracking and the node passes (cmake/VeyraBeauty.cmake).
foreach(kernel Prep Stem Pointwise Depthwise Pool UpAdd Decode)
  veyra_add_spirv_shader(BeautyYuNet${kernel})
endforeach()
foreach(kernel Crop Conv Depthwise Pointwise Decode)
  veyra_add_spirv_shader(BeautyMesh${kernel})
endforeach()
foreach(stage Track Roi Stats Blur Apply)
  veyra_add_spirv_shader(Beauty${stage})
endforeach()
# Frame generation: the RIFE network kernels (fp16 storage) and the Windows
# pack/unpack/shot-change passes.
set(VEYRA_RIFE_FLAGS PROFILE cs_6_2 FLAGS -enable-16bit-types)
veyra_add_spirv_shader(RifeNetConv ${VEYRA_RIFE_FLAGS})
veyra_add_spirv_shader(RifeNetConv OUTPUT RifeNetConvOct4 DEFINES RIFE_OCT=4 ${VEYRA_RIFE_FLAGS})
veyra_add_spirv_shader(RifeNetConv OUTPUT RifeNetConvSplit4 DEFINES RIFE_PIXELS=64 RIFE_SPLIT=4 ${VEYRA_RIFE_FLAGS})
veyra_add_spirv_shader(RifeNetConv OUTPUT RifeNetConvSplit16 DEFINES RIFE_PIXELS=16 RIFE_SPLIT=16 ${VEYRA_RIFE_FLAGS})
# 3x3 convolutions with register blocking: RIFE_PX pixels per thread, per stride and split.
foreach(st 1 2)
  foreach(px 2 4)
    veyra_add_spirv_shader(RifeNetConv3 OUTPUT RifeNetConv3s${st}p${px} DEFINES RIFE_STRIDE=${st} RIFE_PX=${px} ${VEYRA_RIFE_FLAGS})
    veyra_add_spirv_shader(RifeNetConv3 OUTPUT RifeNetConv3s${st}p${px}k4 DEFINES RIFE_STRIDE=${st} RIFE_PX=${px} RIFE_PIXELS=64 RIFE_SPLIT=4 ${VEYRA_RIFE_FLAGS})
    veyra_add_spirv_shader(RifeNetConv3 OUTPUT RifeNetConv3s${st}p${px}k16 DEFINES RIFE_STRIDE=${st} RIFE_PX=${px} RIFE_PIXELS=16 RIFE_SPLIT=16 ${VEYRA_RIFE_FLAGS})
  endforeach()
endforeach()
veyra_add_spirv_shader(RifeNetDeconv2x ${VEYRA_RIFE_FLAGS})
veyra_add_spirv_shader(RifeNetDeconv2x OUTPUT RifeNetDeconv2xOct4 DEFINES RIFE_OCT=4 ${VEYRA_RIFE_FLAGS})
# Cooperative-matrix convolution: needs the vk:: HLSL headers that ship with DXC.
get_filename_component(VEYRA_DXC_DIR "${VEYRA_DXC}" DIRECTORY)
if(EXISTS "${VEYRA_DXC_DIR}/../include/hlsl/vk/khr/cooperative_matrix.h")
  veyra_add_spirv_shader(RifeNetConvCoop PROFILE cs_6_2
    FLAGS -enable-16bit-types -HV 2021 -I "${VEYRA_DXC_DIR}/../include/hlsl")
else()
  message(STATUS "Veyra Linux: DXC without vk/khr/cooperative_matrix.h; RIFE convolutions use the FMA kernels only")
endif()
foreach(shader IN ITEMS RifeNetEltwise RifeNetResize RifeNetGridSample)
  veyra_add_spirv_shader(${shader} ${VEYRA_RIFE_FLAGS})
endforeach()
foreach(shader IN ITEMS RifeFramePack RifeFrameUnpack RifeShotChange
    FgBorderLuma FgBorderFlow FgBorderEdgeVel FgBorderSplat FgBorderResolve)
  veyra_add_spirv_shader(${shader})
endforeach()
add_custom_target(veyra_linux_shaders ALL DEPENDS ${VEYRA_SPIRV_OUTPUTS})

# ---------------------------------------------------------------------------
# Core library: Vulkan device/command plumbing, FFmpeg decode, YUV ingest.
# Shares the platform-neutral pipeline headers with Windows (FrameDescription,
# ColorMetadata, ColorGradeTables, DolbyVisionP5).
# ---------------------------------------------------------------------------
add_library(veyra_linux_core STATIC
  common/Log.cpp
  gfx/VulkanContext.cpp
  gfx/SpirvReflect.cpp
  gfx/ComputePass.cpp
  media/VideoDecoder.cpp
  media/AudioDecoder.cpp
  media/AudioOutput.cpp
  media/CaptureAudio.cpp
  media/V4l2Capture.cpp
  media/VideoEncoder.cpp
  engine/YuvIngest.cpp
  engine/EffectChain.cpp
  engine/LutLibrary.cpp
  beauty/ModelPaths.cpp
  beauty/YuNetVk.cpp
  beauty/FaceMeshVk.cpp
  beauty/FaceTrackerVk.cpp
  fg/OnnxEval.cpp
  fg/RifePlan.cpp
  fg/RifeScale.cpp
  fg/RifeVk.cpp
  fg/FrameInterpolator.cpp
  fg/BorderGuard.cpp
  "${PROJECT_SOURCE_DIR}/src/beauty/OnnxLite.cpp"
  "${PROJECT_SOURCE_DIR}/src/beauty/TfliteLite.cpp"
  # Shared with Windows (portable C++).
  "${PROJECT_SOURCE_DIR}/src/engine/ColorLut.cpp"
  "${PROJECT_SOURCE_DIR}/src/pipeline/ColorGradeTables.cpp"
  "${PROJECT_SOURCE_DIR}/src/pipeline/SmaaLookupTables.cpp"
)
target_include_directories(veyra_linux_core PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}"
  "${PROJECT_SOURCE_DIR}/include")
target_link_libraries(veyra_linux_core PUBLIC
  Vulkan::Vulkan PkgConfig::FFMPEG PkgConfig::PIPEWIRE Threads::Threads)
target_compile_definitions(veyra_linux_core PUBLIC
  VEYRA_DISPLAY_VERSION="${VEYRA_DISPLAY_VERSION}")
# Development trees: beauty models downloaded into deps/models (never in Git).
target_compile_definitions(veyra_linux_core PRIVATE
  VEYRA_SOURCE_MODEL_DIR="${PROJECT_SOURCE_DIR}/deps/models")
target_compile_options(veyra_linux_core PRIVATE -Wall -Wextra -Wno-missing-field-initializers)
# Shared Windows source: keeps a helper only some of its callers use.
set_source_files_properties("${PROJECT_SOURCE_DIR}/src/engine/ColorLut.cpp" PROPERTIES COMPILE_OPTIONS -Wno-unused-function)
add_dependencies(veyra_linux_core veyra_linux_shaders)

add_executable(veyra_linux
  app/main.cpp
  app/PlaybackEngine.cpp
  app/FgPlayback.cpp
  app/Exporter.cpp
  app/LiveRecorder.cpp
  app/PresentReadback.cpp
  app/VirtualCameraOutput.cpp
  app/Probe.cpp
  app/VideoView.cpp
  app/VideoView.h
  app/SelfTest.cpp
  app/SettingsStore.cpp
  app/EffectSelfTest.cpp
  app/BeautySelfTest.cpp
  app/FgSelfTest.cpp
  app/UiBridge.cpp
  app/UiBridge.h
)
set_target_properties(veyra_linux PROPERTIES AUTOMOC ON)
qt_add_resources(veyra_linux veyra_linux_qml PREFIX "/veyra" BASE app FILES app/qml/Main.qml app/qml/Overlay.qml)
set_target_properties(veyra_linux PROPERTIES OUTPUT_NAME "veyra")
target_link_libraries(veyra_linux PRIVATE veyra_linux_core Qt6::Core Qt6::Gui Qt6::Qml Qt6::Quick Qt6::DBus)
target_compile_options(veyra_linux PRIVATE -Wall -Wextra -Wno-missing-field-initializers)
# Build tree: shaders resolve next to the binary dir; install tree: share/veyra.
target_compile_definitions(veyra_linux PRIVATE
  VEYRA_BUILD_SHADER_DIR="${VEYRA_SPIRV_DIR}")

# Development check of the frame-generation CPU reference against ONNX Runtime
# (tools/rife_models/check_cpu_eval.py). Not installed.
add_executable(veyra_fg_eval fg/EvalTool.cpp)
target_link_libraries(veyra_fg_eval PRIVATE veyra_linux_core)
target_compile_options(veyra_fg_eval PRIVATE -Wall -Wextra -Wno-missing-field-initializers)

include(GNUInstallDirs)
install(TARGETS veyra_linux RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES ${VEYRA_SPIRV_OUTPUTS} DESTINATION ${CMAKE_INSTALL_DATADIR}/veyra/shaders)
install(FILES packaging/io.github.veyra.Veyra.desktop DESTINATION ${CMAKE_INSTALL_DATADIR}/applications)
# The app icon is a 1254 px PNG; icon themes scale it down from the 512 px slot.
install(FILES "${PROJECT_SOURCE_DIR}/assets/veyra-app-icon.png"
  DESTINATION ${CMAKE_INSTALL_DATADIR}/icons/hicolor/512x512/apps RENAME io.github.veyra.Veyra.png)

include(CTest)
if(BUILD_TESTING)
  # Needs a Vulkan device (lavapipe works). Uploads synthetic NV12/P010 frames,
  # runs the real YuvToLinearRgb SPIR-V and compares against a CPU reference.
  add_test(NAME linux_gpu_selftest COMMAND veyra_linux --selftest)
  set_tests_properties(linux_gpu_selftest PROPERTIES TIMEOUT 120
    ENVIRONMENT "QT_QPA_PLATFORM=offscreen")
endif()
