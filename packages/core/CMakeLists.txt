cmake_minimum_required(VERSION 3.16)
project(NitroOnnxCore LANGUAGES CXX)

option(NITRO_ONNX_CORE_BUILD_TESTS "Build the standalone core tests" OFF)

# Static by default: host builds and the iOS pod want one archive. Android
# overrides this with SHARED so the process has exactly one Environment, one
# execution-provider registry and one session gate across vision and text.
set(NITRO_ONNX_CORE_LIBRARY_TYPE "STATIC" CACHE STRING
    "Library type for nitro_onnx_core: STATIC or SHARED")

set(NITRO_ONNX_ORT_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/onnxruntime/include"
    CACHE PATH "ONNX Runtime C API headers")

# The ORT-free half lives in common/ and is always built: dtype definitions,
# the error type, parallel utilities and the package-to-package tensor
# description. Packages that never run a model configure common/CMakeLists.txt
# directly, so their build never needs ONNX Runtime.
if(NOT TARGET nitro_onnx_core_common)
  add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/common"
                   "${CMAKE_CURRENT_BINARY_DIR}/common")
endif()

# The target name is the prefab module name on Android, and the host tests link
# it through the `nitro_onnx_core` alias below.
add_library(NitroOnnxCore ${NITRO_ONNX_CORE_LIBRARY_TYPE}
  cpp/Api.cpp
  cpp/Dtype.cpp
  cpp/Environment.cpp
  cpp/EpRegistry.cpp
  cpp/Metadata.cpp
  cpp/Session.cpp
  cpp/Tensor.cpp
  # Native session facade for packages that orchestrate inference without JS.
  cpp/session/CoreBackedSession.cpp
  cpp/session/SerializedSession.cpp
)

add_library(nitro_onnx_core ALIAS NitroOnnxCore)

if(NITRO_ONNX_CORE_LIBRARY_TYPE STREQUAL "SHARED")
  # A shared library cannot leave the ORT-free half in a static archive: nothing
  # inside core references those objects, so the linker drops them and every
  # consumer ends up with undefined core::toString / parallelFor / TensorView.
  # Compiling them in is what makes one .so self-contained.
  include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/native_version.cmake")
  target_sources(NitroOnnxCore PRIVATE
    cpp/common/DtypeNames.cpp
    cpp/common/Error.cpp
    cpp/common/NativeVersion.cpp
    cpp/common/Parallel.cpp
    cpp/common/TensorView.cpp)
  target_compile_definitions(NitroOnnxCore PRIVATE
    NITRO_ONNX_NATIVE_API_VERSION="${NITRO_ONNX_NATIVE_API_VERSION}")
else()
  target_link_libraries(NitroOnnxCore PUBLIC nitro_onnx_core_common)
endif()

target_include_directories(NitroOnnxCore
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/cpp
    ${NITRO_ONNX_ORT_INCLUDE_DIR}
)

target_compile_features(NitroOnnxCore PUBLIC cxx_std_20)
target_compile_definitions(NitroOnnxCore PRIVATE
  NITRO_ONNX_CORE_BUILD=1
  NITRO_ONNX_SESSION_BUILD=1)

set_target_properties(NitroOnnxCore PROPERTIES
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN YES
  POSITION_INDEPENDENT_CODE YES
)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(NitroOnnxCore PRIVATE -Wall -Wextra)
endif()

# ONNX Runtime linkage. A consumer that already owns an imported target passes
# NITRO_ONNX_ORT_TARGET; standalone builds pass an archive or a per-ABI
# directory of libonnxruntime.so.
if(DEFINED NITRO_ONNX_ORT_TARGET)
  target_link_libraries(NitroOnnxCore PUBLIC ${NITRO_ONNX_ORT_TARGET})
elseif(DEFINED NITRO_ONNX_ORT_LIBRARY)
  target_link_libraries(NitroOnnxCore PUBLIC ${NITRO_ONNX_ORT_LIBRARY})
elseif(DEFINED NITRO_ONNX_ORT_SHARED_DIR)
  # A plain -L/-l instead of an IMPORTED target: CMake copies imported shared
  # libraries into the build output, which would put a second libonnxruntime.so
  # into this module's artifacts next to the one runtime-android ships.
  target_link_directories(NitroOnnxCore PUBLIC "${NITRO_ONNX_ORT_SHARED_DIR}/${ANDROID_ABI}")
  target_link_libraries(NitroOnnxCore PUBLIC onnxruntime)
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

  add_executable(nitro_onnx_serialized_session_tests cpp/tests/test_serialized_session.cpp)
  target_link_libraries(nitro_onnx_serialized_session_tests PRIVATE nitro_onnx_core)
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(nitro_onnx_serialized_session_tests PRIVATE -Wall -Wextra)
  endif()
  target_include_directories(nitro_onnx_core_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/cpp
    ${NITRO_ONNX_ORT_INCLUDE_DIR})
  if(APPLE)
    # ONNX Runtime's bundled abseil time zone code touches CoreFoundation.
    foreach(_test nitro_onnx_core_tests nitro_onnx_serialized_session_tests)
      target_link_libraries(${_test} PRIVATE "-framework CoreFoundation"
                          "-framework Foundation")
    endforeach()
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
  add_test(NAME nitro_onnx_serialized_session_tests COMMAND nitro_onnx_serialized_session_tests)
endif()
