cmake_minimum_required(VERSION 3.22.1)
project(NitroOnnxVisionCamera)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(NITRO_ONNX_VISION_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../vision" CACHE PATH
    "Path to the sibling vision package")

# AGP unpacks the dependency AAR's prefab package under the Gradle project name,
# not under the CMake target name.
find_package(react-native-nitro-onnx_vision REQUIRED CONFIG)

# Core is one shared library per process. Compiling its ORT-free half in here
# used to be defensible as "stateless", but core::Error's identity is part of the
# contract now: a type thrown by core must be catchable here, and one gate must
# serve both packages.
find_package(react-native-nitro-onnx_core REQUIRED CONFIG)

# Same load-time guard as vision: bake the version read from core's package.json
# so JNI_OnLoad can compare it with the library that was actually resolved.
include(${NITRO_ONNX_VISION_ROOT}/../core/cmake/native_version.cmake)

# Vision's stateless halves (image, YUV, frame source) are compiled straight in,
# exactly like packages/vision/android does: they hold no state, so a second copy
# costs size and buys nothing. Its stage registry is the opposite — a table — and
# that one comes from libNitroOnnxVision.so through the exported API, never compiled
# here. Two tables would mean a handle registered by a detector can never resolve
# in the camera.
add_library(NitroOnnxVisionCamera SHARED
  ../cpp/CameraFrame.cpp
  ../cpp/FrameScheduler.cpp
  ../cpp/FrameSnapshot.cpp
  ../cpp/pipeline/PipelineRunner.cpp
  ../cpp/pipeline/PipelineJson.cpp
  ../cpp/pipeline/JsStage.cpp
  ../cpp/pipeline/JsStageHost.cpp
  ../cpp/jni/SchedulerBridge.cpp
  ../cpp/android/JNIOnLoad.cpp
  ../cpp/android/ImageProxyLease.cpp
  ${NITRO_ONNX_VISION_ROOT}/cpp/Error.cpp
  ${NITRO_ONNX_VISION_ROOT}/cpp/ImageBuffer.cpp
  ${NITRO_ONNX_VISION_ROOT}/cpp/ImageGeometry.cpp
  ${NITRO_ONNX_VISION_ROOT}/cpp/FrameInfo.cpp
  ${NITRO_ONNX_VISION_ROOT}/cpp/PixelFormat.cpp
  ${NITRO_ONNX_VISION_ROOT}/cpp/PreprocessPlan.cpp
  ${NITRO_ONNX_VISION_ROOT}/cpp/TensorBuffer.cpp
  ${NITRO_ONNX_VISION_ROOT}/cpp/Warp.cpp
  ${NITRO_ONNX_VISION_ROOT}/cpp/YuvLayout.cpp
  ${NITRO_ONNX_VISION_ROOT}/cpp/frame_source.cpp
  ${NITRO_ONNX_VISION_ROOT}/cpp/NativeAccess.cpp
  ${NITRO_ONNX_VISION_ROOT}/cpp/internal/allocation_probe.cpp
  ${NITRO_ONNX_VISION_ROOT}/cpp/internal/fused_kernel.cpp
  ${NITRO_ONNX_VISION_ROOT}/cpp/internal/resample.cpp
  ${NITRO_ONNX_VISION_ROOT}/cpp/internal/yuv.cpp
  ${NITRO_ONNX_VISION_ROOT}/cpp/internal/yuv_color.cpp
)
target_include_directories(NitroOnnxVisionCamera PUBLIC
  ../include
)
# Vision's internal kernels include their headers relative to cpp/, same as the
# vision package's own Android build.
target_include_directories(NitroOnnxVisionCamera PRIVATE
  ${NITRO_ONNX_VISION_ROOT}/cpp
)
target_compile_definitions(NitroOnnxVisionCamera PRIVATE
  NITRO_ONNX_VISION_CAMERA_BUILD=1
  NITRO_ONNX_CORE_EXPECTED_VERSION="${NITRO_ONNX_NATIVE_API_VERSION}"
)
target_link_libraries(NitroOnnxVisionCamera
  log
  react-native-nitro-onnx_core::NitroOnnxCore
  # Interface headers (vision's and core's public ones) plus the exported stage
  # registry: resolveStage / stageHandleOf / releaseStage.
  react-native-nitro-onnx_vision::NitroOnnxVision
)

# Generates the HybridObject registry, the JNI specs and the fbjni/ReactAndroid
# link line. It must stay last: it appends sources to this target.
include(${CMAKE_SOURCE_DIR}/../nitrogen/generated/android/NitroOnnxVisionCamera+autolinking.cmake)
