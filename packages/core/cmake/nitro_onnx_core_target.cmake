# ------------------------------------------------------------------------------
# nitro_onnx_core_target.cmake
# Defines the NitroOnnxCore target and its options.
#
# Included, not added as a subdirectory: AGP publishes what it finds in
# android_gradle_build.json under the bare target name, and a target defined one
# directory down shows up as "NitroOnnxCore::@<hash>". The match then fails, the
# prefab module reports an empty export list, and every consumer of the AAR
# links no core at all (symptom: undefined nitro_onnx::core::* at link time).
# Both entries — the host CMakeLists.txt and android/CMakeLists.txt — therefore
# include this file in their own scope, and locate sources through
# CMAKE_CURRENT_LIST_DIR rather than the caller's source dir.
# ------------------------------------------------------------------------------

set(_core_dir "${CMAKE_CURRENT_LIST_DIR}/..")

option(NITRO_ONNX_CORE_BUILD_TESTS "Build the standalone core tests" OFF)

# Static by default: host builds and the iOS pod want one archive. Android
# overrides this with SHARED so the process has exactly one Environment, one
# execution-provider registry and one session gate across vision and text.
set(NITRO_ONNX_CORE_LIBRARY_TYPE "STATIC" CACHE STRING
    "Library type for nitro_onnx_core: STATIC or SHARED")

set(NITRO_ONNX_ORT_INCLUDE_DIR "${_core_dir}/../thirdparty/onnxruntime/include"
    CACHE PATH "ONNX Runtime C API headers")

# The ORT-free half lives in common/ and is always built: dtype definitions,
# the error type, parallel utilities and the package-to-package tensor
# description. Packages that never run a model configure common/CMakeLists.txt
# directly, so their build never needs ONNX Runtime.
if(NOT TARGET nitro_onnx_core_common)
  add_subdirectory("${_core_dir}/common" "${CMAKE_CURRENT_BINARY_DIR}/common")
endif()

# The target name is the prefab module name on Android, and the host tests link
# it through the `nitro_onnx_core` alias below.
add_library(NitroOnnxCore ${NITRO_ONNX_CORE_LIBRARY_TYPE}
  ${_core_dir}/cpp/Api.cpp
  ${_core_dir}/cpp/Dtype.cpp
  ${_core_dir}/cpp/Environment.cpp
  ${_core_dir}/cpp/EpRegistry.cpp
  ${_core_dir}/cpp/Evidence.cpp
  ${_core_dir}/cpp/Metadata.cpp
  ${_core_dir}/cpp/Session.cpp
  ${_core_dir}/cpp/Tensor.cpp
  ${_core_dir}/cpp/internal/coreml_options.cpp
  # Native session facade for packages that orchestrate inference without JS.
  ${_core_dir}/cpp/session/CoreBackedSession.cpp
  ${_core_dir}/cpp/session/SerializedSession.cpp
)

add_library(nitro_onnx_core ALIAS NitroOnnxCore)

if(NITRO_ONNX_CORE_LIBRARY_TYPE STREQUAL "SHARED")
  # A shared library cannot leave the ORT-free half in a static archive: nothing
  # inside core references those objects, so the linker drops them and every
  # consumer ends up with undefined core::toString / parallelFor / TensorView.
  # Compiling them in is what makes one .so self-contained.
  include("${_core_dir}/cmake/native_version.cmake")
  target_sources(NitroOnnxCore PRIVATE
    ${_core_dir}/cpp/common/DtypeNames.cpp
    ${_core_dir}/cpp/common/Error.cpp
    ${_core_dir}/cpp/common/Json.cpp
    ${_core_dir}/cpp/common/NativeVersion.cpp
    ${_core_dir}/cpp/common/Parallel.cpp
    ${_core_dir}/cpp/common/TensorView.cpp)
  target_compile_definitions(NitroOnnxCore PRIVATE
    NITRO_ONNX_NATIVE_API_VERSION="${NITRO_ONNX_NATIVE_API_VERSION}")
else()
  target_link_libraries(NitroOnnxCore PUBLIC nitro_onnx_core_common)
endif()

target_include_directories(NitroOnnxCore
  PUBLIC
    $<BUILD_INTERFACE:${_core_dir}/include>
    $<INSTALL_INTERFACE:include>
  PRIVATE
    ${_core_dir}/cpp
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

  add_executable(nitro_onnx_core_tests ${_core_dir}/cpp/tests/test_core.cpp)
  target_link_libraries(nitro_onnx_core_tests PRIVATE nitro_onnx_core)

  add_executable(nitro_onnx_serialized_session_tests
                 ${_core_dir}/cpp/tests/test_serialized_session.cpp)
  target_link_libraries(nitro_onnx_serialized_session_tests PRIVATE nitro_onnx_core)

  add_executable(nitro_onnx_concurrency_tests
                 ${_core_dir}/cpp/tests/test_concurrency.cpp)
  target_link_libraries(nitro_onnx_concurrency_tests PRIVATE nitro_onnx_core)

  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(nitro_onnx_serialized_session_tests PRIVATE -Wall -Wextra)
    target_compile_options(nitro_onnx_concurrency_tests PRIVATE -Wall -Wextra)
  endif()
  target_include_directories(nitro_onnx_core_tests PRIVATE
    ${_core_dir}/cpp
    ${NITRO_ONNX_ORT_INCLUDE_DIR})
  if(APPLE)
    # ONNX Runtime's bundled abseil time zone code touches CoreFoundation.
    foreach(_test
        nitro_onnx_core_tests
        nitro_onnx_serialized_session_tests
        nitro_onnx_concurrency_tests)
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
  add_test(NAME nitro_onnx_concurrency_tests COMMAND nitro_onnx_concurrency_tests)
endif()
