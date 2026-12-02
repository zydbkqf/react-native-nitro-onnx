cmake_minimum_required(VERSION 3.16)
project(NitroOnnxCore LANGUAGES CXX)

option(NITRO_ONNX_CORE_BUILD_TESTS "Build the standalone core tests" OFF)

set(NITRO_ONNX_ORT_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/onnxruntime/include"
    CACHE PATH "ONNX Runtime C API headers")

# Common is the ORT-free half of core: dtype definitions, parallel utilities and
# the package-to-package tensor description. Vision links this instead of the
# full core, so an image build never drags ONNX Runtime headers or libraries
# along, and Vision can be compiled and tested as a standalone tree.
#
# elementSize() moved to DtypeNames.cpp so TensorView::validate can compute byte
# counts without ONNX Runtime; Dtype.cpp keeps only the ORT type mapping.
add_library(nitro_onnx_core_common STATIC
  cpp/DtypeNames.cpp
  cpp/Parallel.cpp
  cpp/TensorView.cpp
)

target_include_directories(nitro_onnx_core_common
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

target_compile_features(nitro_onnx_core_common PUBLIC cxx_std_20)

# The native API version is the npm version, read here instead of typed into a
# header so a release cannot ship one without the other.
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/package.json" _nitro_core_package_json)
string(REGEX MATCH "\"version\": \"([0-9]+[.][0-9]+[.][0-9]+)\"" _nitro_core_version_match "${_nitro_core_package_json}")
set(NITRO_ONNX_NATIVE_API_VERSION "${CMAKE_MATCH_1}")
if(NOT NITRO_ONNX_NATIVE_API_VERSION MATCHES "^[0-9]+[.][0-9]+[.][0-9]+$")
  message(FATAL_ERROR "could not read version from packages/core/package.json")
endif()

target_compile_definitions(nitro_onnx_core_common
  PRIVATE NITRO_ONNX_CORE_BUILD=1
  PUBLIC NITRO_ONNX_NATIVE_API_VERSION="${NITRO_ONNX_NATIVE_API_VERSION}"
)

set_target_properties(nitro_onnx_core_common PROPERTIES
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN YES
  POSITION_INDEPENDENT_CODE YES
)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(nitro_onnx_core_common PRIVATE -Wall -Wextra)
endif()

add_library(nitro_onnx_core STATIC
  cpp/Api.cpp
  cpp/Dtype.cpp
  cpp/Environment.cpp
  cpp/EpRegistry.cpp
  cpp/Error.cpp
  cpp/Metadata.cpp
  cpp/Session.cpp
  cpp/Tensor.cpp
)

target_link_libraries(nitro_onnx_core PUBLIC nitro_onnx_core_common)

target_include_directories(nitro_onnx_core
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/cpp
    ${NITRO_ONNX_ORT_INCLUDE_DIR}
)

target_compile_features(nitro_onnx_core PUBLIC cxx_std_20)
target_compile_definitions(nitro_onnx_core PRIVATE NITRO_ONNX_CORE_BUILD=1)

set_target_properties(nitro_onnx_core PROPERTIES
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN YES
  POSITION_INDEPENDENT_CODE YES
)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(nitro_onnx_core PRIVATE -Wall -Wextra)
endif()

# ONNX Runtime linkage. A consumer that already owns an imported target passes
# NITRO_ONNX_ORT_TARGET; standalone builds pass an archive or a per-ABI
# directory of libonnxruntime.so.
if(DEFINED NITRO_ONNX_ORT_TARGET)
  target_link_libraries(nitro_onnx_core PUBLIC ${NITRO_ONNX_ORT_TARGET})
elseif(DEFINED NITRO_ONNX_ORT_LIBRARY)
  target_link_libraries(nitro_onnx_core PUBLIC ${NITRO_ONNX_ORT_LIBRARY})
elseif(DEFINED NITRO_ONNX_ORT_SHARED_DIR)
  add_library(nitro_onnx_ort SHARED IMPORTED)
  set_target_properties(nitro_onnx_ort PROPERTIES
    IMPORTED_LOCATION "${NITRO_ONNX_ORT_SHARED_DIR}/${ANDROID_ABI}/libonnxruntime.so")
  target_link_libraries(nitro_onnx_core PUBLIC nitro_onnx_ort)
else()
  message(FATAL_ERROR
    "ONNX Runtime linkage is required. Set NITRO_ONNX_ORT_TARGET, "
    "NITRO_ONNX_ORT_LIBRARY or NITRO_ONNX_ORT_SHARED_DIR.")
endif()

if(NITRO_ONNX_CORE_BUILD_TESTS)
  if(NOT DEFINED NITRO_ONNX_ORT_TARGET
     AND NOT DEFINED NITRO_ONNX_ORT_LIBRARY
     AND NOT DEFINED NITRO_ONNX_ORT_SHARED_DIR)
    message(FATAL_ERROR
      "NITRO_ONNX_CORE_BUILD_TESTS needs NITRO_ONNX_ORT_TARGET, "
      "NITRO_ONNX_ORT_LIBRARY or NITRO_ONNX_ORT_SHARED_DIR")
  endif()

  add_executable(nitro_onnx_core_tests cpp/tests/test_core.cpp)
  target_link_libraries(nitro_onnx_core_tests PRIVATE nitro_onnx_core)
  target_include_directories(nitro_onnx_core_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/cpp
    ${NITRO_ONNX_ORT_INCLUDE_DIR})
  if(APPLE)
    # ONNX Runtime's bundled abseil time zone code touches CoreFoundation.
    target_link_libraries(nitro_onnx_core_tests PRIVATE "-framework CoreFoundation"
                        "-framework Foundation")
  endif()
  if(DEFINED NITRO_ONNX_ORT_SHARED_DIR AND NOT DEFINED NITRO_ONNX_ORT_TARGET
     AND NOT DEFINED NITRO_ONNX_ORT_LIBRARY)
    # Tests link the imported shared runtime; keep it findable at run time.
    set(_nitro_ort_rpath "${NITRO_ONNX_ORT_SHARED_DIR}")
    if(DEFINED ANDROID_ABI)
      set(_nitro_ort_rpath "${NITRO_ONNX_ORT_SHARED_DIR}/${ANDROID_ABI}")
    endif()
    set_target_properties(nitro_onnx_core_tests PROPERTIES
      BUILD_RPATH "${_nitro_ort_rpath}")
  endif()
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(nitro_onnx_core_tests PRIVATE -Wall -Wextra)
  endif()

  enable_testing()
  add_test(NAME nitro_onnx_core_tests COMMAND nitro_onnx_core_tests)
endif()

# ORT-free tests for the package-to-package contract (TensorView, NativeResult,
# version). They link core_common only, so they run on a machine that has no
# ONNX Runtime, which is exactly where most contract work happens.
option(NITRO_ONNX_CORE_BUILD_CONTRACT_TESTS
       "Build the ORT-free native contract tests" OFF)
if(NITRO_ONNX_CORE_BUILD_CONTRACT_TESTS)
  add_executable(nitro_onnx_contract_tests cpp/tests/test_native_contract.cpp)
  target_link_libraries(nitro_onnx_contract_tests PRIVATE nitro_onnx_core_common)
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(nitro_onnx_contract_tests PRIVATE -Wall -Wextra)
  endif()
  enable_testing()
  add_test(NAME nitro_onnx_contract_tests COMMAND nitro_onnx_contract_tests)
endif()
