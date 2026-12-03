cmake_minimum_required(VERSION 3.16)
project(NitroOnnxIntegration LANGUAGES C CXX)

option(NITRO_ONNX_INTEGRATION_BUILD_TESTS "Build the standalone integration checks" OFF)

# Core first: vision links core_common when that target already exists, and
# compiling Parallel.cpp twice in one binary is a duplicate symbol waiting for a
# build order change to surface.
if(NOT TARGET nitro_onnx_core)
  add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../../../core" "${CMAKE_CURRENT_BINARY_DIR}/core")
endif()
if(NOT TARGET nitro_onnx_vision)
  add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../.." "${CMAKE_CURRENT_BINARY_DIR}/vision")
endif()
# The decode driver composes the model task layer with the inference chain, so
# everything it returns is a models type.
if(NOT TARGET nitro_onnx_models)
  add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../models" "${CMAKE_CURRENT_BINARY_DIR}/models")
endif()

set(INTEGRATION_SOURCES
  ImageInput.cpp
  NativeDetect.cpp
  NativeRunOnImage.cpp
  RunOnImage.cpp
)

add_library(nitro_onnx_integration STATIC ${INTEGRATION_SOURCES})

target_include_directories(nitro_onnx_integration
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../../include>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../../include>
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
  add_executable(nitro_onnx_integration_tests tests/test_integration.cpp)
  target_link_libraries(nitro_onnx_integration_tests PRIVATE nitro_onnx_integration)
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(nitro_onnx_integration_tests PRIVATE -Wall -Wextra)
  endif()
  add_test(NAME nitro_onnx_integration_tests COMMAND nitro_onnx_integration_tests)

  # The end-to-end native chain needs a real ONNX Runtime and a model, so it is a
  # separate binary: everything else here must run on a machine with neither.
  add_executable(nitro_onnx_integration_native_tests
    tests/test_native_run_on_image.cpp)
  # Same ONNX Runtime requirement, separate binary: the decode chain is what
  # P3-5 delivers and it should be able to fail alone.
  add_executable(nitro_onnx_integration_detect_tests
    tests/test_native_detect.cpp)
  # Real exports instead of synthetic graphs; skips unless the weights are on
  # disk (cpp/tests/download_real_models.sh).
  add_executable(nitro_onnx_integration_real_model_tests
    tests/test_real_models.cpp)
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
