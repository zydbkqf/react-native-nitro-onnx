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

# Core arrives as a header-only prefab package from Gradle because it is a project
# dependency, so its exported target carries no IMPORTED_LOCATION. Fall back to
# linking the .so AGP did publish, by directory. The copy this puts into this
# AAR's jniLibs is excluded in build.gradle: libNitroOnnxCore.so ships once, in
# vision's AAR, and a second copy only creates a merge conflict.
get_target_property(NITRO_ONNX_CORE_LOCATION react-native-nitro-onnx_core::NitroOnnxCore IMPORTED_LOCATION)
if(NOT NITRO_ONNX_CORE_LOCATION)
  if(NOT DEFINED NITRO_ONNX_CORE_PREFAB_DIR)
    message(FATAL_ERROR "core resolved as header-only and NITRO_ONNX_CORE_PREFAB_DIR is unset")
  endif()
  string(TOLOWER "${CMAKE_BUILD_TYPE}" NITRO_ONNX_CORE_BUILD_TYPE)
  if(NOT NITRO_ONNX_CORE_BUILD_TYPE STREQUAL "debug")
    set(NITRO_ONNX_CORE_BUILD_TYPE "release")
  endif()
  set(NITRO_ONNX_CORE_SHARED_DIR
      "${NITRO_ONNX_CORE_PREFAB_DIR}/${NITRO_ONNX_CORE_BUILD_TYPE}/prefab/modules/NitroOnnxCore/libs/android.${CMAKE_ANDROID_ARCH_ABI}")
  if(NOT EXISTS "${NITRO_ONNX_CORE_SHARED_DIR}/libNitroOnnxCore.so")
    message(FATAL_ERROR "libNitroOnnxCore.so not found in ${NITRO_ONNX_CORE_SHARED_DIR}")
  endif()
endif()

# Vision has the same shape: when it resolves as header-only the exported target
# leaves resolveStage and overlay::describe undefined, so the .so is named by path
# from the prefab package vision's own build publishes.
get_target_property(NITRO_ONNX_VISION_LOCATION react-native-nitro-onnx_vision::NitroOnnxVision IMPORTED_LOCATION)
if(NOT NITRO_ONNX_VISION_LOCATION)
  if(NOT DEFINED NITRO_ONNX_VISION_PREFAB_DIR)
    message(FATAL_ERROR "vision resolved as header-only and NITRO_ONNX_VISION_PREFAB_DIR is unset")
  endif()
  string(TOLOWER "${CMAKE_BUILD_TYPE}" NITRO_ONNX_VISION_BUILD_TYPE)
  if(NOT NITRO_ONNX_VISION_BUILD_TYPE STREQUAL "debug")
    set(NITRO_ONNX_VISION_BUILD_TYPE "release")
  endif()
  set(NITRO_ONNX_VISION_SHARED_DIR
      "${NITRO_ONNX_VISION_PREFAB_DIR}/${NITRO_ONNX_VISION_BUILD_TYPE}/prefab/modules/NitroOnnxVision/libs/android.${CMAKE_ANDROID_ARCH_ABI}")
  if(NOT EXISTS "${NITRO_ONNX_VISION_SHARED_DIR}/libNitroOnnxVision.so")
    message(FATAL_ERROR "libNitroOnnxVision.so not found in ${NITRO_ONNX_VISION_SHARED_DIR}")
  endif()
endif()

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
  ../cpp/pipeline/PipelineFrame.cpp
  ../cpp/pipeline/PipelineJson.cpp
  ../cpp/pipeline/ContextBinary.cpp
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
if(NITRO_ONNX_CORE_SHARED_DIR)
  target_link_directories(NitroOnnxVisionCamera PRIVATE "${NITRO_ONNX_CORE_SHARED_DIR}")
endif()
if(NITRO_ONNX_VISION_SHARED_DIR)
  target_link_directories(NitroOnnxVisionCamera PRIVATE "${NITRO_ONNX_VISION_SHARED_DIR}")
endif()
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
# Header-only prefab for core: the imported target only carries include
# directories, so the .so has to be named explicitly.
if(NITRO_ONNX_CORE_SHARED_DIR)
  target_link_libraries(NitroOnnxVisionCamera "${NITRO_ONNX_CORE_SHARED_DIR}/libNitroOnnxCore.so")
endif()
if(NITRO_ONNX_VISION_SHARED_DIR)
  target_link_libraries(NitroOnnxVisionCamera "${NITRO_ONNX_VISION_SHARED_DIR}/libNitroOnnxVision.so")
endif()

# Generates the HybridObject registry, the JNI specs and the fbjni/ReactAndroid
# link line. It must stay last: it appends sources to this target.
include(${CMAKE_SOURCE_DIR}/../nitrogen/generated/android/NitroOnnxVisionCamera+autolinking.cmake)
