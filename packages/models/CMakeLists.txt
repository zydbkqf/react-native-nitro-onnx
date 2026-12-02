cmake_minimum_required(VERSION 3.16)
project(NitroOnnxModels LANGUAGES C CXX)

option(NITRO_ONNX_MODELS_BUILD_TESTS "Build the standalone model-layer checks" OFF)

# Soul of this package: it consumes Vision's geometry and options and CoreCommon's
# tensors, and it never touches ONNX Runtime types. The dependencies below are
# deliberately the ORT-free half plus vision — inference arrives through
# integration::runOnImage at P3-5, and the link line gains nitro_onnx_integration
# and nitro_onnx_session then, not before. Declaring them now would make this
# package's own unit tests need an ONNX Runtime install for no reason.
if(NOT TARGET nitro_onnx_core_common)
  add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../core-common"
                   "${CMAKE_CURRENT_BINARY_DIR}/core-common")
endif()
if(NOT TARGET nitro_onnx_vision)
  add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../vision"
                   "${CMAKE_CURRENT_BINARY_DIR}/vision")
endif()

set(MODELS_SOURCES
  cpp/ModelPreprocess.cpp
)

add_library(nitro_onnx_models STATIC ${MODELS_SOURCES})

target_include_directories(nitro_onnx_models
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_link_libraries(nitro_onnx_models PUBLIC nitro_onnx_vision nitro_onnx_core_common)
target_compile_features(nitro_onnx_models PUBLIC cxx_std_20)
target_compile_definitions(nitro_onnx_models PRIVATE NITRO_ONNX_MODELS_BUILD=1)

set_target_properties(nitro_onnx_models PROPERTIES
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN YES
  POSITION_INDEPENDENT_CODE YES
)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(nitro_onnx_models PRIVATE -Wall -Wextra)
endif()

if(NITRO_ONNX_MODELS_BUILD_TESTS)
  enable_testing()
  add_executable(nitro_onnx_models_tests cpp/tests/test_model_preprocess.cpp)
  target_link_libraries(nitro_onnx_models_tests PRIVATE nitro_onnx_models)
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(nitro_onnx_models_tests PRIVATE -Wall -Wextra)
  endif()
  add_test(NAME nitro_onnx_models_tests COMMAND nitro_onnx_models_tests)
endif()
