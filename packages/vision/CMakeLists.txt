cmake_minimum_required(VERSION 3.16)
project(NitroOnnxVision LANGUAGES C CXX)

option(NITRO_ONNX_VISION_BUILD_TESTS "Build the standalone vision tests" OFF)
# Vendored decoders are part of the library, not an option: one install decodes
# JPEG/PNG/WebP on every CMake platform. iOS/SPM builds fall back to ImageIO
# because building libjpeg-turbo's SIMD assembly inside a pod is not viable.
option(NITRO_ONNX_VISION_BUILD_BENCH "Build the preprocessing benchmark harness" OFF)

# ------------------------------------------------------------------------------
# Bindings
#
# The Nitro-generated specs and the four objects in cpp/ form one library named
# after nitro.json's androidCxxLibName, so nitrogen's autolinking file can hand
# its sources to the same target inside an app.
#
# NitroModules and JSI live outside this repository (node_modules or pods), so a
# standalone build has to be told where they are; without them the binding is not
# built at all rather than failing deep inside a generated header.
# ------------------------------------------------------------------------------
set(NITRO_NITRO_MODULES_CPP_DIR "" CACHE PATH
    "Path to react-native-nitro-modules/cpp (contains core/, views/, threading/)")
set(NITRO_JSI_INCLUDE_DIR "" CACHE PATH
    "Path to ReactCommon/jsi (contains jsi/jsi.h)")

set(NITRO_ONNX_VISION_HAS_BINDINGS OFF)
if(NITRO_NITRO_MODULES_CPP_DIR AND NITRO_JSI_INCLUDE_DIR)
  foreach(_required
      "${NITRO_NITRO_MODULES_CPP_DIR}/core/core/ArrayBuffer.hpp"
      "${NITRO_JSI_INCLUDE_DIR}/jsi/jsi.h")
    if(NOT EXISTS "${_required}")
      message(FATAL_ERROR "Missing ${_required}; check the two cache paths above.")
    endif()
  endforeach()
  set(NITRO_ONNX_VISION_HAS_BINDINGS ON)
endif()

# Headers are included as <NitroModules/...>, which is how pods and Gradle present
# them; a checkout is not laid out that way, so the missing directory level is
# built as a staging directory of links.
set(NITRO_MODULES_STAGING "${CMAKE_CURRENT_BINARY_DIR}/nitro_modules")
if(NITRO_ONNX_VISION_HAS_BINDINGS)
  file(GLOB_RECURSE _nitro_headers LIST_DIRECTORIES false
       "${NITRO_NITRO_MODULES_CPP_DIR}/*.hpp" "${NITRO_NITRO_MODULES_CPP_DIR}/*.h")
  foreach(_header ${_nitro_headers})
    get_filename_component(_name "${_header}" NAME)
    set(_link "${NITRO_MODULES_STAGING}/NitroModules/${_name}")
    if(NOT EXISTS "${_link}")
      file(MAKE_DIRECTORY "${NITRO_MODULES_STAGING}/NitroModules")
      file(CREATE_LINK "${_header}" "${_link}" SYMBOLIC)
    endif()
  endforeach()
endif()

# The scalar reference defines correctness, so a fast-math flag anywhere in the
# global configuration destroys it: target_compile_options only appends, it
# cannot delete an inherited flag, and fast-math is not reversible per
# translation unit. Fail configure instead of producing an oracle that quietly
# disagrees with the specification (see dev/p2-0-baseline.md §14).
foreach(_flag_var CMAKE_CXX_FLAGS CMAKE_CXX_FLAGS_RELEASE CMAKE_CXX_FLAGS_RELWITHDEBINFO
                   CMAKE_CXX_FLAGS_MINSIZEREL CMAKE_CXX_FLAGS_DEBUG)
  if(${_flag_var} MATCHES "(^| )(fast-math|Ofast|fp:fast)")
    message(FATAL_ERROR
      "${_flag_var} contains a fast-math flag (${${_flag_var}}). The scalar reference cannot "
      "recover strict IEEE semantics per translation unit; remove the flag before building vision.")
  endif()
endforeach()

add_subdirectory(thirdparty)

set(VISION_SOURCES
  cpp/Error.cpp
  cpp/ImageBuffer.cpp
  cpp/frame_source.cpp
  cpp/YuvLayout.cpp
  cpp/FrameInfo.cpp
  cpp/ImageGeometry.cpp
  cpp/PixelFormat.cpp
  cpp/PreprocessPlan.cpp
  cpp/TensorBuffer.cpp
  cpp/Warp.cpp
  cpp/internal/allocation_probe.cpp
  cpp/internal/fused_kernel.cpp
  cpp/internal/resample.cpp
  cpp/internal/yuv.cpp
  cpp/internal/yuv_color.cpp
  cpp/NativeAccess.cpp
  cpp/PipelineStage.cpp
  cpp/Decoder.cpp
)

if(ANDROID)
  list(APPEND VISION_SOURCES cpp/platform/PlatformDecode.android.cpp)
else()
  list(APPEND VISION_SOURCES cpp/platform/PlatformDecode.none.cpp)
endif()

# Vision owns pixels; it needs core's ORT-free half only — dtype, parallelFor and
# the package-to-package tensor description. That half is a separate CMake entry
# point inside core, so a standalone image build simply builds it, and nothing
# here can reach ONNX Runtime through a target or an include path.
if(NOT TARGET nitro_onnx_core_common)
  add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../core/common"
                       "${CMAKE_CURRENT_BINARY_DIR}/core-common")
endif()

add_library(nitro_onnx_vision STATIC ${VISION_SOURCES})

# PUBLIC: preprocess.hpp and tensor_buffer.hpp include core/dtype.hpp, so the
# core include directory is part of vision's interface, not an implementation
# detail. nitro_onnx_core_common is ORT-free, which is the whole point.
target_link_libraries(nitro_onnx_vision PUBLIC nitro_onnx_core_common)

target_compile_definitions(nitro_onnx_vision PUBLIC NITRO_ONNX_VISION_HAVE_JPEG=1
                                                       NITRO_ONNX_VISION_HAVE_PNG=1
                                                       NITRO_ONNX_VISION_HAVE_WEBP=1)
target_link_libraries(nitro_onnx_vision PRIVATE jpeg-static png_static webp ${CMAKE_DL_LIBS})
  # The upstream build systems configure their headers through directory scope
  # rather than exported target properties, so the include paths are spelled out
  # here: source tree for the public headers, binary tree for the generated
  # jconfig.h / pnglibconf.h.
  set(VISION_CODEC_INCLUDE_DIRS
    ${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/libjpeg-turbo/src
    ${CMAKE_CURRENT_BINARY_DIR}/thirdparty/libjpeg-turbo
    ${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/libpng
    ${CMAKE_CURRENT_BINARY_DIR}/thirdparty/libpng
    ${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/libwebp/src
  )
  target_include_directories(nitro_onnx_vision PRIVATE ${VISION_CODEC_INCLUDE_DIRS})

target_include_directories(nitro_onnx_vision
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/cpp
)

target_compile_features(nitro_onnx_vision PUBLIC cxx_std_20)
target_compile_definitions(nitro_onnx_vision PRIVATE NITRO_ONNX_VISION_BUILD=1)

set_target_properties(nitro_onnx_vision PROPERTIES
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN YES
  POSITION_INDEPENDENT_CODE YES
)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(nitro_onnx_vision PRIVATE -Wall -Wextra)
endif()

# Dependency guard. Vision owns pixels and geometry only; ONNX Runtime arrives
# at the integration layer, never here. Fail configure instead of discovering an
# accidental ORT dependency months later.
get_target_property(_vision_link_libraries nitro_onnx_vision LINK_LIBRARIES)
foreach(_library ${_vision_link_libraries})
  string(TOLOWER "${_library}" _library_lower)
  if(_library_lower MATCHES "onnxruntime" OR _library_lower MATCHES "nitro_onnx_ort")
    message(FATAL_ERROR "nitro_onnx_vision must not link ONNX Runtime: ${_library}")
  endif()
endforeach()

get_target_property(_vision_include_directories nitro_onnx_vision INTERFACE_INCLUDE_DIRECTORIES)
foreach(_directory ${_vision_include_directories})
  string(TOLOWER "${_directory}" _directory_lower)
  if(_directory_lower MATCHES "onnxruntime")
    message(FATAL_ERROR "nitro_onnx_vision must not expose ONNX Runtime headers: ${_directory}")
  endif()
endforeach()

if(NITRO_ONNX_VISION_BUILD_BENCH)

  add_executable(nitro_onnx_vision_bench_ep cpp/bench/bench_ep.cpp)
  target_link_libraries(nitro_onnx_vision_bench_ep PRIVATE nitro_onnx_vision nitro_onnx_core)
  if(NOT MSVC)
    target_compile_options(nitro_onnx_vision_bench_ep PRIVATE -O2)
  endif()

  add_executable(nitro_onnx_vision_bench cpp/bench/bench_preprocess.cpp)
  target_link_libraries(nitro_onnx_vision_bench PRIVATE nitro_onnx_vision)
  if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    # A benchmark built without -O2 measures the compiler, not the pipeline.
    target_compile_options(nitro_onnx_vision_bench PRIVATE -O2)
  endif()
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(nitro_onnx_vision_bench PRIVATE -Wall -Wextra)
  endif()
endif()

if(NITRO_ONNX_VISION_BUILD_TESTS)
  # Scalar reference: its own object library, its own floating-point flags, linked
  # only into the reference tests. It never enters nitro_onnx_vision, so no
  # production binary carries the oracle and no optimisation of the production
  # kernels can reach it. Do not add these sources to VISION_SOURCES.
  add_library(nitro_onnx_vision_reference OBJECT cpp/internal/scalar_reference.cpp)
  target_compile_features(nitro_onnx_vision_reference PRIVATE cxx_std_20)
  target_include_directories(nitro_onnx_vision_reference PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../core/include)
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(nitro_onnx_vision_reference PRIVATE
      -ffp-contract=off -fno-fast-math -Wall -Wextra)
  elseif(MSVC)
    target_compile_options(nitro_onnx_vision_reference PRIVATE /fp:precise)
  endif()

  add_executable(nitro_onnx_vision_reference_tests
    cpp/tests/test_reference.cpp
    $<TARGET_OBJECTS:nitro_onnx_vision_reference>)
  target_link_libraries(nitro_onnx_vision_reference_tests PRIVATE nitro_onnx_vision)
  target_include_directories(nitro_onnx_vision_reference_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/cpp)
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(nitro_onnx_vision_reference_tests PRIVATE -Wall -Wextra)
  endif()
  add_test(NAME nitro_onnx_vision_reference_tests COMMAND nitro_onnx_vision_reference_tests)

  add_executable(nitro_onnx_vision_native_tests cpp/tests/test_native_access.cpp)
  target_link_libraries(nitro_onnx_vision_native_tests PRIVATE nitro_onnx_vision)
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(nitro_onnx_vision_native_tests PRIVATE -Wall -Wextra)
  endif()
  add_test(NAME nitro_onnx_vision_native_tests COMMAND nitro_onnx_vision_native_tests)

  add_executable(nitro_onnx_vision_tests cpp/tests/test_vision.cpp)
  target_link_libraries(nitro_onnx_vision_tests PRIVATE nitro_onnx_vision)
  target_include_directories(nitro_onnx_vision_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/cpp)
  # The decoder tests encode with the same vendored libraries, so they need the
  # codec headers; the feature macros come from the library's PUBLIC definitions.
  target_include_directories(nitro_onnx_vision_tests PRIVATE ${VISION_CODEC_INCLUDE_DIRS})
  target_link_libraries(nitro_onnx_vision_tests PRIVATE jpeg-static png_static webp)

  add_executable(nitro_onnx_vision_codec_tests cpp/tests/test_decode.cpp)
  target_link_libraries(nitro_onnx_vision_codec_tests PRIVATE nitro_onnx_vision jpeg-static
                                                             png_static webp)
  target_include_directories(nitro_onnx_vision_codec_tests PRIVATE ${VISION_CODEC_INCLUDE_DIRS})
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(nitro_onnx_vision_codec_tests PRIVATE -Wall -Wextra)
  endif()
  add_test(NAME nitro_onnx_vision_codec_tests COMMAND nitro_onnx_vision_codec_tests)

  
add_executable(nitro_onnx_vision_frame_source_tests cpp/tests/test_frame_source.cpp)
target_link_libraries(nitro_onnx_vision_frame_source_tests PRIVATE nitro_onnx_vision)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(nitro_onnx_vision_frame_source_tests PRIVATE -Wall -Wextra)
endif()
add_test(NAME nitro_onnx_vision_frame_source_tests COMMAND nitro_onnx_vision_frame_source_tests)

add_executable(nitro_onnx_vision_frame_tests cpp/tests/test_frame_info.cpp)
target_link_libraries(nitro_onnx_vision_frame_tests PRIVATE NitroOnnxVision)
add_test(NAME nitro_onnx_vision_frame_tests COMMAND nitro_onnx_vision_frame_tests)

# Pure C++: the registry only stores weak references, so no Nitro headers and no
# runtime are needed to check how handles live and die.
add_executable(nitro_onnx_vision_pipeline_stage_tests cpp/tests/test_pipeline_stage.cpp)
target_link_libraries(nitro_onnx_vision_pipeline_stage_tests PRIVATE nitro_onnx_vision)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(nitro_onnx_vision_pipeline_stage_tests PRIVATE -Wall -Wextra)
endif()
add_test(NAME nitro_onnx_vision_pipeline_stage_tests COMMAND nitro_onnx_vision_pipeline_stage_tests)

add_executable(nitro_onnx_vision_preprocess_tests cpp/tests/test_preprocess.cpp)
  target_link_libraries(nitro_onnx_vision_preprocess_tests PRIVATE nitro_onnx_vision)
  target_include_directories(nitro_onnx_vision_preprocess_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/cpp)
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(nitro_onnx_vision_preprocess_tests PRIVATE -Wall -Wextra)
  endif()
  add_test(NAME nitro_onnx_vision_preprocess_tests COMMAND nitro_onnx_vision_preprocess_tests)

  # Needs the ORT-backed session through NitroOnnxVision, so an image-only
  # configure cannot build it.
  if(NITRO_ONNX_VISION_WITH_INFERENCE)
    add_executable(nitro_onnx_vision_embedding_tests cpp/tests/test_embedding_engine.cpp)
    target_link_libraries(nitro_onnx_vision_embedding_tests PRIVATE NitroOnnxVision)
    target_include_directories(nitro_onnx_vision_embedding_tests PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/cpp
      ${CMAKE_CURRENT_SOURCE_DIR}
      ${CMAKE_CURRENT_SOURCE_DIR}/nitrogen/generated/shared/c++
      ${NITRO_MODULES_STAGING}
      ${NITRO_NITRO_MODULES_CPP_DIR}
      ${NITRO_JSI_INCLUDE_DIR})
    target_compile_definitions(nitro_onnx_vision_embedding_tests PRIVATE
      NITRO_ONNX_TEST_FIXTURES="${CMAKE_CURRENT_SOURCE_DIR}/cpp/tests/fixtures")
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
      target_compile_options(nitro_onnx_vision_embedding_tests PRIVATE -Wall -Wextra)
    endif()
    add_test(NAME nitro_onnx_vision_embedding_tests COMMAND nitro_onnx_vision_embedding_tests)
  endif()

  add_executable(nitro_onnx_vision_warp_tests cpp/tests/test_warp.cpp)
  target_link_libraries(nitro_onnx_vision_warp_tests PRIVATE nitro_onnx_vision)
  target_include_directories(nitro_onnx_vision_warp_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/cpp)
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(nitro_onnx_vision_warp_tests PRIVATE -Wall -Wextra)
  endif()
  add_test(NAME nitro_onnx_vision_warp_tests COMMAND nitro_onnx_vision_warp_tests)
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(nitro_onnx_vision_tests PRIVATE -Wall -Wextra)
  endif()

  enable_testing()
  add_test(NAME nitro_onnx_vision_tests COMMAND nitro_onnx_vision_tests)
endif()

# ------------------------------------------------------------------------------
# The inference half of the package
#
# vision now ships three more libraries: the model task layer (ORT-free), the
# session binding and the integration driver. The last two need ONNX Runtime, so
# they are opt-in: a consumer that only preprocesses images enables nothing here
# and still gets a pure ORT-free target, exactly as before the merge.
#
# `NITRO_ONNX_VISION_WITH_INFERENCE=OFF` keeps CI able to build and test the
# ORT-free half on a machine with no runtime installed.
# ------------------------------------------------------------------------------
option(NITRO_ONNX_VISION_WITH_INFERENCE "Also build the session and integration layers" OFF)
option(NITRO_ONNX_VISION_BUILD_MODEL_TESTS "Build the model-layer checks" OFF)
option(NITRO_ONNX_VISION_BUILD_INFERENCE_TESTS "Build the session/integration checks" OFF)

# The subprojects kept their own test switches when they lived in their own
# packages; map the package-level switch onto them so one configure turns on
# everything, and register their tests in this directory's test run.
set(NITRO_ONNX_MODELS_BUILD_TESTS ${NITRO_ONNX_VISION_BUILD_MODEL_TESTS})
set(NITRO_ONNX_INTEGRATION_BUILD_TESTS ${NITRO_ONNX_VISION_BUILD_INFERENCE_TESTS})
if(NITRO_ONNX_VISION_BUILD_MODEL_TESTS OR NITRO_ONNX_VISION_BUILD_INFERENCE_TESTS)
  enable_testing()
endif()

add_subdirectory(cpp/models)

if(NITRO_ONNX_VISION_WITH_INFERENCE)
  add_subdirectory(cpp/integration)
endif()

# ------------------------------------------------------------------------------
# Nitro binding
#
# Named after nitro.json's androidCxxLibName so nitrogen's autolinking file can
# add its generated sources to this same target inside an app. The four objects
# are always part of it; the generated spec sources are added here only for a
# standalone build, because in an app the autolinking file supplies them.
# ------------------------------------------------------------------------------
if(NOT NITRO_ONNX_VISION_HAS_BINDINGS)
  # The name still has to exist: consumers add_subdirectory this package to get
  # the preprocessing layer and must not be forced to supply Nitro headers.
  add_library(NitroOnnxVision INTERFACE)
  target_link_libraries(NitroOnnxVision INTERFACE nitro_onnx_vision)
  return()
endif()

add_library(NitroOnnxVision STATIC
  cpp/ImageObject.cpp
  cpp/PipelineObject.cpp
  cpp/CodecObject.cpp
  cpp/DetectorObject.cpp
  cpp/QuadObject.cpp
  cpp/SegmenterObject.cpp
  cpp/OcrObject.cpp
  cpp/ImageEmbedderObject.cpp
  cpp/FaceRecognizerObject.cpp
  cpp/EmbeddingEngine.cpp
  cpp/FaceAlign.cpp
  cpp/VisionDecode.cpp
  cpp/NitroOnnxVision.cpp
  cpp/NativeBridge.cpp
)
target_include_directories(NitroOnnxVision
  PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include"
  PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../core/include"
)
target_link_libraries(NitroOnnxVision PUBLIC nitro_onnx_vision)
# The binding objects own a native session, so they need core when it is built
# standalone; inside an app the pod/Gradle wiring supplies the same library.
if(TARGET nitro_onnx_core)
  target_link_libraries(NitroOnnxVision PUBLIC nitro_onnx_core)
endif()
target_compile_features(NitroOnnxVision PUBLIC cxx_std_20)
target_compile_definitions(NitroOnnxVision PRIVATE NITRO_ONNX_VISION_VERSION="0.3.16")
set_target_properties(NitroOnnxVision PROPERTIES
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN YES
  POSITION_INDEPENDENT_CODE YES
)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(NitroOnnxVision PRIVATE -Wall -Wextra)
endif()

if(NITRO_ONNX_VISION_HAS_BINDINGS)
  target_sources(NitroOnnxVision PRIVATE
    nitrogen/generated/shared/c++/HybridImageSpec.cpp
    nitrogen/generated/shared/c++/HybridImagePipelineSpec.cpp
    nitrogen/generated/shared/c++/HybridImageCodecSpec.cpp
    nitrogen/generated/shared/c++/HybridDetectorSpec.cpp
    nitrogen/generated/shared/c++/HybridOcrSpec.cpp
    nitrogen/generated/shared/c++/HybridOnnxVisionSpec.cpp
  )
  # Headers are included as <NitroModules/...>, which is how pods and Gradle
  # present them; the staging directory above supplies that one level for a
  # checkout.
  target_include_directories(NitroOnnxVision PRIVATE
    "${NITRO_MODULES_STAGING}"
    "${NITRO_NITRO_MODULES_CPP_DIR}"
    "${NITRO_JSI_INCLUDE_DIR}"
    # The binding sources include generated specs by their `nitrogen/...` path so
    # the name cannot resolve to another Nitro pod's identically named header.
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/nitrogen/generated/shared/c++"
  )

  if(NITRO_ONNX_VISION_BUILD_TESTS)
    # Conversions and the synthetic view need no HybridObject, so this one runs
    # outside an app: it is the regression gate for the binding's mapping layer.
    add_executable(nitro_onnx_vision_binding_tests cpp/tests/test_binding_conversions.cpp)
    target_include_directories(nitro_onnx_vision_binding_tests PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/cpp
      ${CMAKE_CURRENT_SOURCE_DIR}
      ${CMAKE_CURRENT_SOURCE_DIR}/nitrogen/generated/shared/c++
      ${NITRO_MODULES_STAGING}
      ${NITRO_NITRO_MODULES_CPP_DIR}
      ${NITRO_JSI_INCLUDE_DIR})
    target_link_libraries(nitro_onnx_vision_binding_tests PRIVATE nitro_onnx_vision)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
      target_compile_options(nitro_onnx_vision_binding_tests PRIVATE -Wall -Wextra)
    endif()
    add_test(NAME nitro_onnx_vision_binding_tests COMMAND nitro_onnx_vision_binding_tests)
  endif()
endif()
