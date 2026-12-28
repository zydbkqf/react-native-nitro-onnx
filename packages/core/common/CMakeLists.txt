cmake_minimum_required(VERSION 3.16)
project(NitroOnnxCoreCommon LANGUAGES CXX)

option(NITRO_ONNX_CORE_COMMON_BUILD_TESTS "Build the ORT-free contract tests" OFF)

# The native API version is the npm package version, read here so a standalone
# configure and a parent project agree. A caller may override it.
if(NOT DEFINED NITRO_ONNX_NATIVE_API_VERSION)
  file(READ "${CMAKE_CURRENT_SOURCE_DIR}/../package.json" _core_package)
  string(REGEX MATCH "\"version\":[[:space:]]*\"([^\"]+)\"" _version_match "${_core_package}")
  set(NITRO_ONNX_NATIVE_API_VERSION "${CMAKE_MATCH_1}")
endif()

# The ORT-free half of core: dtype definitions, the error type, parallel
# helpers, the package-to-package tensor description and the native API
# version. It is a separate target, and a separate CMake entry point here, so a
# package that never runs a model can build it without ONNX Runtime.
#
# Nothing here may include an onnxruntime header or the ORT-facing headers in
# core (session.hpp, tensor.hpp, environment.hpp).
add_library(nitro_onnx_core_common STATIC
  ../cpp/common/DtypeNames.cpp
  ../cpp/common/Error.cpp
  ../cpp/common/Json.cpp
  ../cpp/common/NativeVersion.cpp
  ../cpp/common/Parallel.cpp
  ../cpp/common/TensorView.cpp
)

target_include_directories(nitro_onnx_core_common
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../include>
    $<INSTALL_INTERFACE:include>
)

target_compile_features(nitro_onnx_core_common PUBLIC cxx_std_20)

# The native API version is the npm version, read here instead of typed into a
# header so a release cannot ship one without the other.
include("${CMAKE_CURRENT_SOURCE_DIR}/../cmake/native_version.cmake")

target_compile_definitions(nitro_onnx_core_common
  PRIVATE
    NITRO_ONNX_CORE_BUILD=1
    NITRO_ONNX_NATIVE_API_VERSION="${NITRO_ONNX_NATIVE_API_VERSION}"
)

set_target_properties(nitro_onnx_core_common PROPERTIES
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN YES
  POSITION_INDEPENDENT_CODE YES
)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(nitro_onnx_core_common PRIVATE -Wall -Wextra)
endif()

# An accidental ONNX Runtime include in this half would defeat the whole point
# of the target.
get_target_property(_common_includes nitro_onnx_core_common INTERFACE_INCLUDE_DIRECTORIES)
foreach(_directory ${_common_includes})
  string(TOLOWER "${_directory}" _directory_lower)
  if(_directory_lower MATCHES "onnxruntime")
    message(FATAL_ERROR "nitro_onnx_core_common must not expose ONNX Runtime headers")
  endif()
endforeach()

if(NITRO_ONNX_CORE_COMMON_BUILD_TESTS)
  add_executable(nitro_onnx_core_contract_tests ../cpp/tests/test_core_contract.cpp)
  target_link_libraries(nitro_onnx_core_contract_tests PRIVATE nitro_onnx_core_common)
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(nitro_onnx_core_contract_tests PRIVATE -Wall -Wextra)
  endif()
  enable_testing()
  add_test(NAME nitro_onnx_core_contract_tests COMMAND nitro_onnx_core_contract_tests)
endif()
