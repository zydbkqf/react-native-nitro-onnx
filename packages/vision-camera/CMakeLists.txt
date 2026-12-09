cmake_minimum_required(VERSION 3.16)
project(NitroOnnxVisionCamera LANGUAGES C CXX)

option(NITRO_ONNX_VISION_CAMERA_BUILD_TESTS "Build the standalone scheduler tests" OFF)
option(NITRO_ONNX_VISION_CAMERA_BUILD_IOS_BRIDGE_TESTS
       "Build the iOS bridge test (Apple hosts only, needs CoreVideo)" OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(VISION_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../vision" CACHE PATH
    "Path to the sibling vision package, which owns the frame lease contract")

# The frame contract lives in vision; this package never redefines it. Only the
# translation units the scheduler actually needs are pulled in, so a host build
# does not drag in the decoders or ONNX Runtime.
add_library(NitroOnnxVisionCamera STATIC
  cpp/CameraFrame.cpp
  cpp/FrameScheduler.cpp
  cpp/FrameSnapshot.cpp
  ${VISION_ROOT}/cpp/frame_source.cpp
)
# Public headers pull in vision's frame contract (which in turn pulls core),
# so consumers need those include directories too, not just this library.
target_include_directories(NitroOnnxVisionCamera
  PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include ${VISION_ROOT}/include ${VISION_ROOT}/../core/include
)
target_compile_definitions(NitroOnnxVisionCamera PRIVATE NITRO_ONNX_VISION_CAMERA_BUILD=1)
set_target_properties(NitroOnnxVisionCamera PROPERTIES CXX_VISIBILITY_PRESET hidden)

if(NITRO_ONNX_VISION_CAMERA_BUILD_TESTS)
  add_executable(nitro_onnx_vision_camera_scheduler_tests cpp/tests/test_frame_scheduler.cpp)
  target_link_libraries(nitro_onnx_vision_camera_scheduler_tests NitroOnnxVisionCamera)

  add_executable(nitro_onnx_vision_camera_snapshot_tests cpp/tests/test_frame_snapshot.cpp)
  target_link_libraries(nitro_onnx_vision_camera_snapshot_tests NitroOnnxVisionCamera)
endif()

if(NITRO_ONNX_VISION_CAMERA_BUILD_IOS_BRIDGE_TESTS)
  # ObjC++ is only needed by the bridge; keeping it out of the shared library
  # target leaves the Android build untouched.
  enable_language(OBJCXX)
  if(NOT TARGET nitro_onnx_core_common)
    add_subdirectory("${VISION_ROOT}/../core/common" "${CMAKE_CURRENT_BINARY_DIR}/core-common")
  endif()
  add_executable(nitro_onnx_vision_camera_ios_bridge_tests
    ios/CameraSchedulerBridge.mm
    ios/tests/test_camera_bridge.mm
    cpp/CameraFrame.cpp
    cpp/FrameScheduler.cpp
    ${VISION_ROOT}/cpp/Error.cpp
    ${VISION_ROOT}/cpp/ImageBuffer.cpp
    ${VISION_ROOT}/cpp/ImageGeometry.cpp
    ${VISION_ROOT}/cpp/FrameInfo.cpp
    ${VISION_ROOT}/cpp/PixelFormat.cpp
    ${VISION_ROOT}/cpp/PreprocessPlan.cpp
    ${VISION_ROOT}/cpp/TensorBuffer.cpp
    ${VISION_ROOT}/cpp/Warp.cpp
    ${VISION_ROOT}/cpp/YuvLayout.cpp
    ${VISION_ROOT}/cpp/frame_source.cpp
    ${VISION_ROOT}/cpp/NativeAccess.cpp
    ${VISION_ROOT}/cpp/internal/allocation_probe.cpp
    ${VISION_ROOT}/cpp/internal/fused_kernel.cpp
    ${VISION_ROOT}/cpp/internal/resample.cpp
    ${VISION_ROOT}/cpp/internal/yuv.cpp
    ${VISION_ROOT}/cpp/internal/yuv_color.cpp
  )
  target_include_directories(nitro_onnx_vision_camera_ios_bridge_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/ios
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${VISION_ROOT}/include
    ${VISION_ROOT}/cpp
    ${VISION_ROOT}/../core/include
  )
  target_link_libraries(nitro_onnx_vision_camera_ios_bridge_tests
    nitro_onnx_core_common "-framework CoreVideo" "-framework CoreFoundation" "-framework Foundation")
endif()

# ------------------------------------------------------------------------------
# Pipeline runner (P7-D2)
#
# The runner is the one place that composes a frame with a stage chain, so it
# needs vision's pixel handle and Nitro's context map at once. That is why it is
# a separate target from the scheduler library: the scheduler must stay buildable
# with neither of them.
# ------------------------------------------------------------------------------
option(NITRO_ONNX_VISION_CAMERA_BUILD_PIPELINE_TESTS "Build the stage-chain checks" OFF)
set(NITRO_NITRO_MODULES_CPP_DIR "" CACHE PATH
    "Path to react-native-nitro-modules/cpp (contains core/, views/, threading/)")

if(NITRO_ONNX_VISION_CAMERA_BUILD_PIPELINE_TESTS)
  if(NOT TARGET nitro_onnx_vision)
    add_subdirectory("${VISION_ROOT}" "${CMAKE_CURRENT_BINARY_DIR}/vision")
  endif()

  # <NitroModules/...> is how pods and Gradle present those headers; a checkout
  # is not laid out that way, so the missing level is a directory of links.
  set(_nitro_stage "${CMAKE_CURRENT_BINARY_DIR}/nitro_modules/NitroModules")
  file(MAKE_DIRECTORY "${_nitro_stage}")
  foreach(_header AnyMap.hpp Null.hpp)
    if(NOT EXISTS "${_nitro_stage}/${_header}")
      file(CREATE_LINK "${NITRO_NITRO_MODULES_CPP_DIR}/core/core/${_header}"
           "${_nitro_stage}/${_header}" SYMBOLIC)
    endif()
  endforeach()
  if(NOT EXISTS "${_nitro_stage}/NitroDefines.hpp")
    file(CREATE_LINK "${NITRO_NITRO_MODULES_CPP_DIR}/core/utils/NitroDefines.hpp"
         "${_nitro_stage}/NitroDefines.hpp" SYMBOLIC)
  endif()

  add_executable(nitro_onnx_vision_camera_pipeline_tests
    cpp/tests/test_pipeline_runner.cpp
    cpp/pipeline/PipelineRunner.cpp
    # PipelineSnapshot::assemble resolves JS handles through this registry.
    cpp/pipeline/JsStage.cpp
    cpp/pipeline/PipelineFrame.cpp
    cpp/pipeline/PipelineJson.cpp
    cpp/pipeline/ContextBinary.cpp
    # overlay::describe reads the context keys the stages wrote; it needs the
    # parsing halves of the stage files, not ONNX Runtime, so the JSON half of a
    # result can be tested on a machine with no inference installed.
    ${VISION_ROOT}/cpp/integration/OverlayDescribe.cpp
    ${VISION_ROOT}/cpp/integration/DetectorStage.cpp
    ${VISION_ROOT}/cpp/integration/FaceStage.cpp
    ${VISION_ROOT}/cpp/integration/OcrStage.cpp
    ${VISION_ROOT}/cpp/integration/SegmenterStage.cpp
    # The map's own definitions: an app gets them from NitroModules' binary.
    "${NITRO_NITRO_MODULES_CPP_DIR}/core/core/AnyMap.cpp")
  target_link_libraries(nitro_onnx_vision_camera_pipeline_tests PRIVATE
    NitroOnnxVisionCamera nitro_onnx_vision)
  target_include_directories(nitro_onnx_vision_camera_pipeline_tests PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/nitro_modules"
    "${CMAKE_CURRENT_BINARY_DIR}/nitro_modules/NitroModules")
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_definitions(nitro_onnx_vision_camera_pipeline_tests PRIVATE NITRO_ONNX_INTEGRATION_HAVE_ANYMAP=1)
    target_compile_options(nitro_onnx_vision_camera_pipeline_tests PRIVATE -Wall -Wextra)
  endif()

  # JS function stages: the handoff, its timeout, and stop() cancellation. No
  # JSI here — the function's thread safety is Nitro's, this checks the contract
  # the runner relies on.
  add_executable(nitro_onnx_vision_camera_js_stage_tests
    cpp/tests/test_js_stage.cpp
    cpp/pipeline/JsStage.cpp
    "${NITRO_NITRO_MODULES_CPP_DIR}/core/core/AnyMap.cpp")
  target_link_libraries(nitro_onnx_vision_camera_js_stage_tests PRIVATE
    NitroOnnxVisionCamera nitro_onnx_vision)
  target_include_directories(nitro_onnx_vision_camera_js_stage_tests PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/nitro_modules"
    "${CMAKE_CURRENT_BINARY_DIR}/nitro_modules/NitroModules")
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(nitro_onnx_vision_camera_js_stage_tests PRIVATE -Wall -Wextra)
  endif()

  # The bridge half: JSON on the way in and out, plus the handle's result slot.
  # Same sources as the runner, because they are the same translation units the
  # app links; only the JNI wrappers are left out, since they need a JVM.
  add_executable(nitro_onnx_vision_camera_bridge_tests
    cpp/tests/test_pipeline_bridge.cpp
    cpp/pipeline/PipelineRunner.cpp
    cpp/pipeline/JsStage.cpp
    cpp/pipeline/PipelineFrame.cpp
    cpp/pipeline/PipelineJson.cpp
    cpp/pipeline/ContextBinary.cpp
    # overlay::describe reads the context keys the stages wrote; it needs the
    # parsing halves of the stage files, not ONNX Runtime, so the JSON half of a
    # result can be tested on a machine with no inference installed.
    ${VISION_ROOT}/cpp/integration/OverlayDescribe.cpp
    ${VISION_ROOT}/cpp/integration/DetectorStage.cpp
    ${VISION_ROOT}/cpp/integration/FaceStage.cpp
    ${VISION_ROOT}/cpp/integration/OcrStage.cpp
    ${VISION_ROOT}/cpp/integration/SegmenterStage.cpp
    "${NITRO_NITRO_MODULES_CPP_DIR}/core/core/AnyMap.cpp")
  target_link_libraries(nitro_onnx_vision_camera_bridge_tests PRIVATE
    NitroOnnxVisionCamera nitro_onnx_vision)
  target_include_directories(nitro_onnx_vision_camera_bridge_tests PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/nitro_modules"
    "${CMAKE_CURRENT_BINARY_DIR}/nitro_modules/NitroModules")
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_definitions(nitro_onnx_vision_camera_bridge_tests PRIVATE NITRO_ONNX_INTEGRATION_HAVE_ANYMAP=1)
    target_compile_options(nitro_onnx_vision_camera_bridge_tests PRIVATE -Wall -Wextra)
  endif()
endif()
