cmake_minimum_required(VERSION 3.16)
project(NitroOnnxVision LANGUAGES C CXX)

option(NITRO_ONNX_VISION_BUILD_TESTS "Build the standalone vision tests" OFF)
option(NITRO_ONNX_VISION_BUILD_CODECS "Build the vendored JPEG/PNG/WebP decoders" OFF)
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

if(NITRO_ONNX_VISION_BUILD_CODECS)
  add_subdirectory(thirdparty)
endif()

set(VISION_SOURCES
  cpp/Error.cpp
  cpp/ImageBuffer.cpp
  cpp/ImageGeometry.cpp
  cpp/PixelFormat.cpp
  cpp/PreprocessPlan.cpp
  cpp/TensorBuffer.cpp
  cpp/internal/allocation_probe.cpp
  cpp/internal/fused_kernel.cpp
  cpp/internal/resample.cpp
  cpp/internal/yuv.cpp
  cpp/internal/yuv_color.cpp
  cpp/NativeAccess.cpp
)

if(NITRO_ONNX_VISION_BUILD_CODECS)
  list(APPEND VISION_SOURCES cpp/Decoder.cpp)
endif()

# Vision uses only core's ORT-free half (dtype + parallelFor). Linking
# nitro_onnx_core_common keeps ONNX Runtime out of an image-only build; if the
# host project has not exposed that target yet, fall back to the previous
# arrangements rather than failing to configure.
# When no core target is visible (a standalone image build), vision compiles
# core's ORT-free sources itself. Keep the list in sync with core's common
# target: these are exactly the translation units that never touch ONNX Runtime.
set(NITRO_ONNX_CORE_COMMON_SOURCES
  ../core/cpp/DtypeNames.cpp
  ../core/cpp/NativeVersion.cpp
  ../core/cpp/Parallel.cpp
  ../core/cpp/TensorView.cpp)
list(APPEND VISION_SOURCES ${NITRO_ONNX_CORE_COMMON_SOURCES})
if(TARGET nitro_onnx_core_common OR TARGET nitro_onnx_core)
  list(REMOVE_ITEM VISION_SOURCES ${NITRO_ONNX_CORE_COMMON_SOURCES})
endif()

add_library(nitro_onnx_vision STATIC ${VISION_SOURCES})

if(TARGET nitro_onnx_core_common)
  # PUBLIC: preprocess.hpp and tensor_buffer.hpp include core/dtype.hpp, so the
  # core include directory is part of vision's interface, not an implementation
  # detail. nitro_onnx_core_common is ORT-free, which is the whole point.
  target_link_libraries(nitro_onnx_vision PUBLIC nitro_onnx_core_common)
elseif(TARGET nitro_onnx_core)
  target_link_libraries(nitro_onnx_vision PUBLIC nitro_onnx_core)
else()
  target_include_directories(nitro_onnx_vision PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../core/include>)
  # Core's version symbol has no CMake target here, so its macro comes from the
  # same package.json read that core's own build uses.
  include("${CMAKE_CURRENT_SOURCE_DIR}/../core/cmake/native_version.cmake")
  target_compile_definitions(nitro_onnx_vision PRIVATE
    NITRO_ONNX_CORE_BUILD=1
    NITRO_ONNX_NATIVE_API_VERSION="${NITRO_ONNX_NATIVE_API_VERSION}"
  )
endif()

if(NITRO_ONNX_VISION_BUILD_CODECS)
  target_compile_definitions(nitro_onnx_vision PRIVATE NITRO_ONNX_VISION_HAVE_JPEG=1
                                                         NITRO_ONNX_VISION_HAVE_PNG=1
                                                         NITRO_ONNX_VISION_HAVE_WEBP=1)
  target_link_libraries(nitro_onnx_vision PRIVATE jpeg-static png_static webp)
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
endif()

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
  if(NITRO_ONNX_VISION_BUILD_CODECS)
    # The decoder tests encode with the same vendored libraries, so they need
    # the codec headers and the matching feature macros.
    target_compile_definitions(nitro_onnx_vision_tests PRIVATE NITRO_ONNX_VISION_HAVE_JPEG=1
                                                                NITRO_ONNX_VISION_HAVE_PNG=1
                                                                NITRO_ONNX_VISION_HAVE_WEBP=1)
    target_include_directories(nitro_onnx_vision_tests PRIVATE ${VISION_CODEC_INCLUDE_DIRS})
    target_link_libraries(nitro_onnx_vision_tests PRIVATE jpeg-static png_static webp)

    add_executable(nitro_onnx_vision_codec_tests cpp/tests/test_decode.cpp)
    target_link_libraries(nitro_onnx_vision_codec_tests PRIVATE nitro_onnx_vision jpeg-static
                                                               png_static webp)
    target_compile_definitions(nitro_onnx_vision_codec_tests PRIVATE NITRO_ONNX_VISION_HAVE_JPEG=1
                                                                      NITRO_ONNX_VISION_HAVE_PNG=1
                                                                      NITRO_ONNX_VISION_HAVE_WEBP=1)
    target_include_directories(nitro_onnx_vision_codec_tests PRIVATE ${VISION_CODEC_INCLUDE_DIRS})
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
      target_compile_options(nitro_onnx_vision_codec_tests PRIVATE -Wall -Wextra)
    endif()
    add_test(NAME nitro_onnx_vision_codec_tests COMMAND nitro_onnx_vision_codec_tests)
  endif()

  add_executable(nitro_onnx_vision_preprocess_tests cpp/tests/test_preprocess.cpp)
  target_link_libraries(nitro_onnx_vision_preprocess_tests PRIVATE nitro_onnx_vision)
  target_include_directories(nitro_onnx_vision_preprocess_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/cpp)
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(nitro_onnx_vision_preprocess_tests PRIVATE -Wall -Wextra)
  endif()
  add_test(NAME nitro_onnx_vision_preprocess_tests COMMAND nitro_onnx_vision_preprocess_tests)
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(nitro_onnx_vision_tests PRIVATE -Wall -Wextra)
  endif()

  enable_testing()
  add_test(NAME nitro_onnx_vision_tests COMMAND nitro_onnx_vision_tests)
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
target_compile_features(NitroOnnxVision PUBLIC cxx_std_20)
target_compile_definitions(NitroOnnxVision PRIVATE NITRO_ONNX_VISION_VERSION="0.3.15")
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
    nitrogen/generated/shared/c++/HybridOnnxVisionSpec.cpp
  )
  # Headers are included as <NitroModules/...>, which is how pods and Gradle
  # present them; the staging directory above supplies that one level for a
  # checkout.
  target_include_directories(NitroOnnxVision PRIVATE
    "${NITRO_MODULES_STAGING}"
    "${NITRO_NITRO_MODULES_CPP_DIR}"
    "${NITRO_JSI_INCLUDE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/nitrogen/generated/shared/c++"
  )

  if(NITRO_ONNX_VISION_BUILD_TESTS)
    # Conversions and the synthetic view need no HybridObject, so this one runs
    # outside an app: it is the regression gate for the binding's mapping layer.
    add_executable(nitro_onnx_vision_binding_tests cpp/tests/test_binding_conversions.cpp)
    target_include_directories(nitro_onnx_vision_binding_tests PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/cpp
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
