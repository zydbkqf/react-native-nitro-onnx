cmake_minimum_required(VERSION 3.16)
project(NitroOnnxIntegration LANGUAGES C CXX)

option(NITRO_ONNX_INTEGRATION_BUILD_TESTS "Build the standalone integration checks" OFF)

# Core first: vision links core_common when that target already exists, and
# compiling Parallel.cpp twice in one binary is a duplicate symbol waiting for a
# build order change to surface.
if(NOT TARGET nitro_onnx_core)
  add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../core" "${CMAKE_CURRENT_BINARY_DIR}/core")
endif()
if(NOT TARGET nitro_onnx_vision)
  add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../vision" "${CMAKE_CURRENT_BINARY_DIR}/vision")
endif()
# The decode driver composes the model task layer with the inference chain, so
# everything it returns is a models type.
if(NOT TARGET nitro_onnx_models)
  add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../models" "${CMAKE_CURRENT_BINARY_DIR}/models")
endif()

set(INTEGRATION_SOURCES
  cpp/ImageInput.cpp
  cpp/NativeDetect.cpp
  cpp/NativeRunOnImage.cpp
  cpp/RunOnImage.cpp
)

add_library(nitro_onnx_integration STATIC ${INTEGRATION_SOURCES})

target_include_directories(nitro_onnx_integration
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    # The native face takes session::NativeSession by reference, so its header is
    # part of integration's interface even though the session library itself is
    # optional here (the Nitro binding pulls it in, a C++-only build need not).
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../session/include>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../models/include>
    $<INSTALL_INTERFACE:include>
)
target_link_libraries(nitro_onnx_integration PUBLIC nitro_onnx_models nitro_onnx_vision nitro_onnx_core)
target_compile_features(nitro_onnx_integration PUBLIC cxx_std_20)
target_compile_definitions(nitro_onnx_integration PRIVATE NITRO_ONNX_INTEGRATION_BUILD=1)

set_target_properties(nitro_onnx_integration PROPERTIES
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN YES
  POSITION_INDEPENDENT_CODE YES
)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(nitro_onnx_integration PRIVATE -Wall -Wextra)
endif()

# Integration is the only package allowed to see both halves. If one of the
# dependency guards ever loosens, this build is the place it shows up: the
# vision target refuses ORT linkage, and this target refuses to compile when its
# sources stop needing exactly vision + core.
if(NITRO_ONNX_INTEGRATION_BUILD_TESTS)
  enable_testing()
  add_executable(nitro_onnx_integration_tests cpp/tests/test_integration.cpp)
  target_link_libraries(nitro_onnx_integration_tests PRIVATE nitro_onnx_integration)
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(nitro_onnx_integration_tests PRIVATE -Wall -Wextra)
  endif()
  add_test(NAME nitro_onnx_integration_tests COMMAND nitro_onnx_integration_tests)

  # The end-to-end native chain needs a real ONNX Runtime and a model, so it is a
  # separate binary: everything else here must run on a machine with neither.
  add_executable(nitro_onnx_integration_native_tests
    cpp/tests/test_native_run_on_image.cpp
    ../session/cpp/CoreBackedSession.cpp)
  # Same ONNX Runtime requirement, separate binary: the decode chain is what
  # P3-5 delivers and it should be able to fail alone.
  add_executable(nitro_onnx_integration_detect_tests
    cpp/tests/test_native_detect.cpp
    ../session/cpp/CoreBackedSession.cpp)
  # Real exports instead of synthetic graphs; skips unless the weights are on
  # disk (cpp/tests/download_real_models.sh).
  add_executable(nitro_onnx_integration_real_model_tests
    cpp/tests/test_real_models.cpp
    ../session/cpp/CoreBackedSession.cpp)
  target_include_directories(nitro_onnx_integration_native_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../session/cpp)
  target_include_directories(nitro_onnx_integration_detect_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../session/cpp)
  target_include_directories(nitro_onnx_integration_real_model_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../session/cpp)
  target_link_libraries(nitro_onnx_integration_native_tests PRIVATE nitro_onnx_integration)
  target_link_libraries(nitro_onnx_integration_detect_tests PRIVATE nitro_onnx_integration)
  target_link_libraries(nitro_onnx_integration_real_model_tests PRIVATE nitro_onnx_integration)
  foreach(_native
      nitro_onnx_integration_native_tests
      nitro_onnx_integration_detect_tests
      nitro_onnx_integration_real_model_tests)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
      target_compile_options(${_native} PRIVATE -Wall -Wextra)
    endif()
  endforeach()
endif()

# ------------------------------------------------------------------------------
# Nitro binding
#
# Named after nitro.json's androidCxxLibName, for the same reason as the other
# packages: nitrogen's autolinking file adds its generated sources to this target
# inside an app. The generated specs are compiled here only for a standalone
# build; in an app the autolinking file supplies them.
#
# Cross-package specs are included by their module name (<NitroOnnxSession/...>),
# which is the name iOS pods and Gradle expose. A checkout is not laid out that
# way, so this build stages two links for the two packages it composes.
# ------------------------------------------------------------------------------
set(NITRO_NITRO_MODULES_CPP_DIR "" CACHE PATH
    "Path to react-native-nitro-modules/cpp (contains core/, views/, threading/)")
set(NITRO_JSI_INCLUDE_DIR "" CACHE PATH
    "Path to ReactCommon/jsi (contains jsi/jsi.h)")

set(NITRO_ONNX_INTEGRATION_HAS_BINDINGS OFF)
if(NITRO_NITRO_MODULES_CPP_DIR AND NITRO_JSI_INCLUDE_DIR)
  foreach(_required
      "${NITRO_NITRO_MODULES_CPP_DIR}/core/core/ArrayBuffer.hpp"
      "${NITRO_JSI_INCLUDE_DIR}/jsi/jsi.h")
    if(NOT EXISTS "${_required}")
      message(FATAL_ERROR "Missing ${_required}; check the two cache paths above.")
    endif()
  endforeach()
  set(NITRO_ONNX_INTEGRATION_HAS_BINDINGS ON)
endif()

if(NOT NITRO_ONNX_INTEGRATION_HAS_BINDINGS)
  # The name has to exist even when nothing is built behind it: consumers add
  # this package for the C++ chain and never supply Nitro headers.
  add_library(NitroOnnxIntegration INTERFACE)
  target_link_libraries(NitroOnnxIntegration INTERFACE nitro_onnx_integration)
  return()
endif()

# The session's native handle is only compiled where the binding exists, so the
# binding build is the one that pulls the session package in.
if(NOT TARGET NitroOnnxSession)
  add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../session" "${CMAKE_CURRENT_BINARY_DIR}/session")
endif()

set(NITRO_INTEGRATION_STAGING "${CMAKE_CURRENT_BINARY_DIR}/nitro_exports")
file(MAKE_DIRECTORY "${NITRO_INTEGRATION_STAGING}")
foreach(_export
    "NitroOnnxSession:../session/nitrogen/generated/shared/c++"
    "NitroOnnxVision:../vision/nitrogen/generated/shared/c++")
  string(REPLACE ":" ";" _pair "${_export}")
  list(GET _pair 0 _alias)
  list(GET _pair 1 _relative)
  set(_link "${NITRO_INTEGRATION_STAGING}/${_alias}")
  if(NOT EXISTS "${_link}")
    file(CREATE_LINK "${CMAKE_CURRENT_SOURCE_DIR}/${_relative}" "${_link}" SYMBOLIC)
  endif()
endforeach()

# The Nitro headers themselves are included as <NitroModules/...>; the staging
# directory adds the one level a checkout does not have, exactly as the other
# packages do.
file(GLOB_RECURSE _nitro_headers LIST_DIRECTORIES false
     "${NITRO_NITRO_MODULES_CPP_DIR}/*.hpp" "${NITRO_NITRO_MODULES_CPP_DIR}/*.h")
foreach(_header ${_nitro_headers})
  get_filename_component(_name "${_header}" NAME)
  set(_link "${NITRO_INTEGRATION_STAGING}/NitroModules/${_name}")
  if(NOT EXISTS "${_link}")
    file(MAKE_DIRECTORY "${NITRO_INTEGRATION_STAGING}/NitroModules")
    file(CREATE_LINK "${_header}" "${_link}" SYMBOLIC)
  endif()
endforeach()

add_library(NitroOnnxIntegration STATIC cpp/NitroOnnxIntegration.cpp)
target_sources(NitroOnnxIntegration PRIVATE
  nitrogen/generated/shared/c++/HybridOnnxIntegrationSpec.cpp
)
target_include_directories(NitroOnnxIntegration
  PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include"
  PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/cpp"
    "${NITRO_INTEGRATION_STAGING}"
    "${NITRO_NITRO_MODULES_CPP_DIR}"
    "${NITRO_JSI_INCLUDE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/nitrogen/generated/shared/c++"
)
target_link_libraries(NitroOnnxIntegration PUBLIC
  nitro_onnx_integration
  NitroOnnxVision
  NitroOnnxSession
)
target_compile_features(NitroOnnxIntegration PUBLIC cxx_std_20)
target_compile_definitions(NitroOnnxIntegration PRIVATE NITRO_ONNX_INTEGRATION_VERSION="0.3.16")
set_target_properties(NitroOnnxIntegration PROPERTIES
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN YES
  POSITION_INDEPENDENT_CODE YES
)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(NitroOnnxIntegration PRIVATE -Wall -Wextra)
endif()

if(NITRO_ONNX_INTEGRATION_BUILD_TESTS)
  # Conversions and the snapshot need no HybridObject, so this runs outside an
  # app: it is the regression gate for the part of the binding that maps types.
  add_executable(nitro_onnx_integration_binding_tests cpp/tests/test_binding_conversions.cpp)
  target_include_directories(nitro_onnx_integration_binding_tests PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/nitrogen/generated/shared/c++"
    "${NITRO_INTEGRATION_STAGING}"
    "${NITRO_NITRO_MODULES_CPP_DIR}"
    "${NITRO_JSI_INCLUDE_DIR}")
  target_link_libraries(nitro_onnx_integration_binding_tests PRIVATE nitro_onnx_vision)
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(nitro_onnx_integration_binding_tests PRIVATE -Wall -Wextra)
  endif()
  add_test(NAME nitro_onnx_integration_binding_tests COMMAND nitro_onnx_integration_binding_tests)
endif()
