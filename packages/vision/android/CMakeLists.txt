project(NitroOnnxVision)
cmake_minimum_required(VERSION 3.18.1)
set(CMAKE_CXX_STANDARD 20)

set(CMAKE_VERBOSE_MAKEFILE ON)

# The package root, two levels up from android/.
set(NITRO_ONNX_VISION_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/..")
set(NITRO_ONNX_CORE_COMMON_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../core")
set(NITRO_ONNX_CORE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../core")

# Vendored JPEG/PNG/WebP decoders. Always built on Android: the detector is
# expected to accept encoded bytes, and hand-rolled decoding is not an option.
add_subdirectory(${NITRO_ONNX_VISION_ROOT}/thirdparty ${CMAKE_CURRENT_BINARY_DIR}/thirdparty)

# One shared library for the whole package: the Nitro binding, the image and
# model layers, and the inference layers compiled straight from the core sources
# sources. Gradle builds one .so per ABI, so splitting them into prefab modules
# would only add indirection.
add_library(
  NitroOnnxVision SHARED
  # JNI entry point
  src/main/cpp/cpp-adapter.cpp
  # Image pipeline
  ${NITRO_ONNX_VISION_ROOT}/cpp/Error.cpp
  ${NITRO_ONNX_VISION_ROOT}/cpp/ImageBuffer.cpp
  ${NITRO_ONNX_VISION_ROOT}/cpp/ImageGeometry.cpp
  ${NITRO_ONNX_VISION_ROOT}/cpp/FrameInfo.cpp
  ${NITRO_ONNX_VISION_ROOT}/cpp/PixelFormat.cpp
  ${NITRO_ONNX_VISION_ROOT}/cpp/PreprocessPlan.cpp
  ${NITRO_ONNX_VISION_ROOT}/cpp/TensorBuffer.cpp
  ${NITRO_ONNX_VISION_ROOT}/cpp/Warp.cpp
  ${NITRO_ONNX_VISION_ROOT}/cpp/internal/allocation_probe.cpp
  ${NITRO_ONNX_VISION_ROOT}/cpp/internal/fused_kernel.cpp
  ${NITRO_ONNX_VISION_ROOT}/cpp/internal/resample.cpp
  ${NITRO_ONNX_VISION_ROOT}/cpp/internal/yuv.cpp
  ${NITRO_ONNX_VISION_ROOT}/cpp/internal/yuv_color.cpp
  # Nitro binding
  ${NITRO_ONNX_VISION_ROOT}/cpp/NativeAccess.cpp
  ${NITRO_ONNX_VISION_ROOT}/cpp/PipelineStage.cpp
  ${NITRO_ONNX_VISION_ROOT}/cpp/Decoder.cpp
  ${NITRO_ONNX_VISION_ROOT}/cpp/NativeBridge.cpp
  ${NITRO_ONNX_VISION_ROOT}/cpp/ImageObject.cpp
  ${NITRO_ONNX_VISION_ROOT}/cpp/PipelineObject.cpp
  ${NITRO_ONNX_VISION_ROOT}/cpp/CodecObject.cpp
  ${NITRO_ONNX_VISION_ROOT}/cpp/DetectorObject.cpp
  ${NITRO_ONNX_VISION_ROOT}/cpp/QuadObject.cpp
  ${NITRO_ONNX_VISION_ROOT}/cpp/SegmenterObject.cpp
  ${NITRO_ONNX_VISION_ROOT}/cpp/OcrObject.cpp
  ${NITRO_ONNX_VISION_ROOT}/cpp/ImageEmbedderObject.cpp
  ${NITRO_ONNX_VISION_ROOT}/cpp/FaceRecognizerObject.cpp
  ${NITRO_ONNX_VISION_ROOT}/cpp/EmbeddingEngine.cpp
  ${NITRO_ONNX_VISION_ROOT}/cpp/FaceAlign.cpp
  ${NITRO_ONNX_VISION_ROOT}/cpp/VisionDecode.cpp
  ${NITRO_ONNX_VISION_ROOT}/cpp/platform/PlatformDecode.android.cpp
  ${NITRO_ONNX_VISION_ROOT}/cpp/NitroOnnxVision.cpp
  # Model task layer
  ${NITRO_ONNX_VISION_ROOT}/cpp/models/Error.cpp
  ${NITRO_ONNX_VISION_ROOT}/cpp/models/ModelPreprocess.cpp
  ${NITRO_ONNX_VISION_ROOT}/cpp/models/Classification.cpp
  ${NITRO_ONNX_VISION_ROOT}/cpp/models/Detection.cpp
  ${NITRO_ONNX_VISION_ROOT}/cpp/models/DbDetection.cpp
  ${NITRO_ONNX_VISION_ROOT}/cpp/models/Recognition.cpp
  ${NITRO_ONNX_VISION_ROOT}/cpp/models/Document.cpp
  ${NITRO_ONNX_VISION_ROOT}/cpp/models/BlazeFace.cpp
  ${NITRO_ONNX_VISION_ROOT}/cpp/models/MoveNet.cpp
  ${NITRO_ONNX_VISION_ROOT}/cpp/models/Segmentation.cpp
  # Native session facade (owned by core, no JS face)
  ${NITRO_ONNX_CORE_ROOT}/cpp/session/CoreBackedSession.cpp
  ${NITRO_ONNX_CORE_ROOT}/cpp/session/SerializedSession.cpp
  # Integration
  ${NITRO_ONNX_VISION_ROOT}/cpp/integration/ImageInput.cpp
  ${NITRO_ONNX_VISION_ROOT}/cpp/integration/RunOnImage.cpp
  ${NITRO_ONNX_VISION_ROOT}/cpp/integration/NativeRunOnImage.cpp
  ${NITRO_ONNX_VISION_ROOT}/cpp/integration/NativeDetect.cpp
  ${NITRO_ONNX_VISION_ROOT}/cpp/integration/DetectorStage.cpp
  ${NITRO_ONNX_VISION_ROOT}/cpp/integration/OcrStage.cpp
  ${NITRO_ONNX_VISION_ROOT}/cpp/integration/SegmenterStage.cpp
  ${NITRO_ONNX_VISION_ROOT}/cpp/integration/OverlayDescribe.cpp
  ${NITRO_ONNX_VISION_ROOT}/cpp/integration/FaceStage.cpp
  ${NITRO_ONNX_VISION_ROOT}/cpp/integration/EmbedderStage.cpp
  # ORT-free core half
  ${NITRO_ONNX_CORE_COMMON_ROOT}/cpp/common/DtypeNames.cpp
  ${NITRO_ONNX_CORE_COMMON_ROOT}/cpp/common/Error.cpp
  ${NITRO_ONNX_CORE_COMMON_ROOT}/cpp/common/NativeVersion.cpp
  ${NITRO_ONNX_CORE_COMMON_ROOT}/cpp/common/Parallel.cpp
  ${NITRO_ONNX_CORE_COMMON_ROOT}/cpp/common/TensorView.cpp
  # Inference core
  ${NITRO_ONNX_CORE_ROOT}/cpp/Api.cpp
  ${NITRO_ONNX_CORE_ROOT}/cpp/Dtype.cpp
  ${NITRO_ONNX_CORE_ROOT}/cpp/Environment.cpp
  ${NITRO_ONNX_CORE_ROOT}/cpp/EpRegistry.cpp
  ${NITRO_ONNX_CORE_ROOT}/cpp/Metadata.cpp
  ${NITRO_ONNX_CORE_ROOT}/cpp/Session.cpp
  ${NITRO_ONNX_CORE_ROOT}/cpp/Tensor.cpp
)

include(${CMAKE_CURRENT_SOURCE_DIR}/../nitrogen/generated/android/NitroOnnxVision+autolinking.cmake)

include_directories(
  ${NITRO_ONNX_VISION_ROOT}/include
  ${NITRO_ONNX_VISION_ROOT}/cpp
  ${NITRO_ONNX_VISION_ROOT}/cpp/integration
  ${NITRO_ONNX_VISION_ROOT}/cpp/models
  ${NITRO_ONNX_VISION_ROOT}
  ${NITRO_ONNX_CORE_COMMON_ROOT}/include
  ${NITRO_ONNX_CORE_ROOT}/include
  ${NITRO_ONNX_CORE_ROOT}/cpp
  ${NITRO_ONNX_VISION_ROOT}/thirdparty/libjpeg-turbo/src
  ${CMAKE_CURRENT_BINARY_DIR}/thirdparty/libjpeg-turbo
  ${NITRO_ONNX_VISION_ROOT}/thirdparty/libpng
  ${CMAKE_CURRENT_BINARY_DIR}/thirdparty/libpng
  ${NITRO_ONNX_VISION_ROOT}/thirdparty/libwebp/src
)

# Records layout is declared once, in core: this target compiles the same
# sources, so it borrows the headers from there and links the shared library
# the runtime-android package ships. Nothing is unpacked or downloaded here.
include_directories(${NITRO_ONNX_CORE_ROOT}/thirdparty/onnxruntime/include)

if(NOT DEFINED NITRO_ONNX_ORT_SHARED_DIR)
  message(FATAL_ERROR "NITRO_ONNX_ORT_SHARED_DIR is not set; the Gradle module points it at runtime-android's jniLibs")
endif()

# A plain -L/-l link instead of an IMPORTED target: CMake copies imported
# shared libraries into the build output, which would put a second
# libonnxruntime.so into this AAR next to the one runtime-android ships.
target_link_directories(NitroOnnxVision PRIVATE "${NITRO_ONNX_ORT_SHARED_DIR}/${ANDROID_ABI}")

target_compile_definitions(
  NitroOnnxVision PRIVATE
  NITRO_ONNX_VISION_BUILD=1
  NITRO_ONNX_SESSION_BUILD=1
  NITRO_ONNX_INTEGRATION_BUILD=1
  NITRO_ONNX_INTEGRATION_HAVE_ANYMAP=1
  NITRO_ONNX_MODELS_BUILD=1
  NITRO_ONNX_CORE_COMMON_BUILD=1
  NITRO_ONNX_CORE_BUILD=1
  NITRO_ONNX_VISION_VERSION="0.3.16"
  NITRO_ONNX_NATIVE_API_VERSION="0.3.16"
  NITRO_ONNX_VISION_HAVE_JPEG=1
  NITRO_ONNX_VISION_HAVE_PNG=1
  NITRO_ONNX_VISION_HAVE_WEBP=1
)

# Hide everything by default and rely on NITRO_ONNX_VISION_API to opt in: the
# export macro is already on every class that has out-of-line members, and a
# prefab consumer links against this .so across a dylib boundary, so a symbol
# that is visible by accident only hides the mistake until a later refactor.
# Inline members are hidden too: consumers instantiate their own copy from the
# header, which is what the `= default` destructors already assume.
target_compile_options(NitroOnnxVision PRIVATE
  -fvisibility=hidden
  -fvisibility-inlines-hidden
)

find_library(LOG_LIB log)
find_library(Z_LIB z)
target_link_libraries(
  NitroOnnxVision
  ${LOG_LIB}
  ${Z_LIB}
  android
  onnxruntime
  jpeg-static
  png_static
  webp
  ${CMAKE_DL_LIBS}
)
