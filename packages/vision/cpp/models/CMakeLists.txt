cmake_minimum_required(VERSION 3.16)
project(NitroOnnxModels LANGUAGES C CXX)

option(NITRO_ONNX_MODELS_BUILD_TESTS "Build the standalone model-layer checks" OFF)

# Soul of this package: it consumes Vision's geometry and options and CoreCommon's
# tensors, and it never touches ONNX Runtime types. The dependencies below are
# deliberately the ORT-free half plus vision. Inference is composed by
# integration::runOnImageDetect, which depends on this package rather than the
# other way round; declaring integration here would point the dependency back at
# this package and make its own unit tests need an ONNX Runtime install.
if(NOT TARGET nitro_onnx_core_common)
  add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../../../core/common"
                       "${CMAKE_CURRENT_BINARY_DIR}/core-common")
endif()
if(NOT TARGET nitro_onnx_vision)
  add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../.."
                   "${CMAKE_CURRENT_BINARY_DIR}/vision")
endif()

set(MODELS_SOURCES
  Error.cpp
  ModelPreprocess.cpp
  Classification.cpp
  Detection.cpp
  DbDetection.cpp
  Recognition.cpp
  Document.cpp
  BlazeFace.cpp
  MoveNet.cpp
  Segmentation.cpp
)

add_library(nitro_onnx_models STATIC ${MODELS_SOURCES})

target_include_directories(nitro_onnx_models
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../../include>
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
  foreach(_test model_preprocess classification detection db_detection recognition document blazeface movenet segmentation)
    add_executable(nitro_onnx_models_${_test}_tests "tests/test_${_test}.cpp")
    target_link_libraries(nitro_onnx_models_${_test}_tests PRIVATE nitro_onnx_models)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
      target_compile_options(nitro_onnx_models_${_test}_tests PRIVATE -Wall -Wextra)
    endif()
    add_test(NAME nitro_onnx_models_${_test}_tests COMMAND nitro_onnx_models_${_test}_tests)
  endforeach()
endif()
