cmake_minimum_required(VERSION 3.16)
project(NitroOnnxSession LANGUAGES C CXX)

option(NITRO_ONNX_SESSION_BUILD_TESTS "Build the standalone session binding checks" OFF)

# ------------------------------------------------------------------------------
# Bindings
#
# The Nitro-generated sources and the two objects in cpp/ are one library, named
# after nitro.json's androidCxxLibName so that nitrogen's autolinking file can
# add its sources to the same target when the package is built inside an app.
#
# NitroModules and JSI headers live outside this repository (the app's node_modules
# or pods), so a standalone build has to be told where they are. Without them the
# bindings are not built at all instead of failing deep inside a generated header.
# ------------------------------------------------------------------------------
set(NITRO_NITRO_MODULES_CPP_DIR "" CACHE PATH
    "Path to react-native-nitro-modules/cpp (contains core/, views/, threading/)")
set(NITRO_JSI_INCLUDE_DIR "" CACHE PATH
    "Path to ReactCommon/jsi (contains jsi/jsi.h)")

set(NITRO_ONNX_SESSION_HAS_BINDINGS OFF)
if(NITRO_NITRO_MODULES_CPP_DIR AND NITRO_JSI_INCLUDE_DIR)
  foreach(_required
      "${NITRO_NITRO_MODULES_CPP_DIR}/core/core/ArrayBuffer.hpp"
      "${NITRO_JSI_INCLUDE_DIR}/jsi/jsi.h")
    if(NOT EXISTS "${_required}")
      message(FATAL_ERROR "Missing ${_required}; check the two cache paths above.")
    endif()
  endforeach()
  set(NITRO_ONNX_SESSION_HAS_BINDINGS ON)
endif()

# Nitro headers are included as <NitroModules/...>, which is how the pods and the
# Gradle-resolved include paths present them. A checkout is not laid out that way,
# so the configure step builds the one directory level that is missing: a
# NITRO_MODULES_STAGING/NitroModules/ of links to the real headers.
set(NITRO_MODULES_STAGING "${CMAKE_CURRENT_BINARY_DIR}/nitro_modules")
if(NITRO_ONNX_SESSION_HAS_BINDINGS)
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
  # views/ and threading/ are included with their own prefix, so they need their
  # directories on the include path as well; the flat links above cover the
  # <NitroModules/...> form that core headers use.
  include_directories(
    "${NITRO_MODULES_STAGING}"
    "${NITRO_NITRO_MODULES_CPP_DIR}"
    "${NITRO_JSI_INCLUDE_DIR}"
  )
  include_directories("${CMAKE_CURRENT_SOURCE_DIR}/../../nitrogen/generated/shared/c++")
endif()

# ------------------------------------------------------------------------------
# Core
# ------------------------------------------------------------------------------
# Core is the ORT-facing half of the project and owns Session, Tensor and the
# environment singleton, so this package never compiles it again: a second copy
# in the same binary would give ONNX Runtime two environments.
if(NOT TARGET nitro_onnx_core)
  add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../../../core" "${CMAKE_CURRENT_BINARY_DIR}/core")
endif()

set(SESSION_SOURCES CoreBackedSession.cpp SessionObject.cpp NitroOnnxSession.cpp)

if(NITRO_ONNX_SESSION_HAS_BINDINGS)
  list(APPEND SESSION_SOURCES
    ../../nitrogen/generated/shared/c++/HybridSessionSpec.cpp
    ../../nitrogen/generated/shared/c++/HybridOnnxSessionSpec.cpp
    # The native face needs the generated spec header for its accessor, so it
    # is built only where the binding can be built.
    NativeSession.cpp
  )
endif()

add_library(NitroOnnxSession STATIC ${SESSION_SOURCES})

target_include_directories(NitroOnnxSession
  PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/../../include"
    # The public headers speak in core's types (TensorView, DType), so a consumer
    # compiling them needs core-common on its include path too.
    "${CMAKE_CURRENT_SOURCE_DIR}/../../../core-common/include"
  PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}"
)
target_link_libraries(NitroOnnxSession PUBLIC nitro_onnx_core)
target_compile_features(NitroOnnxSession PUBLIC cxx_std_20)
target_compile_definitions(NitroOnnxSession PRIVATE
  NITRO_ONNX_SESSION_BUILD=1
  NITRO_ONNX_SESSION_VERSION="0.3.16"
)

set_target_properties(NitroOnnxSession PROPERTIES
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN YES
  POSITION_INDEPENDENT_CODE YES
)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(NitroOnnxSession PRIVATE -Wall -Wextra)
endif()

if(NITRO_ONNX_SESSION_BUILD_TESTS)
  enable_testing()
  add_executable(NitroOnnxSessionTests tests/test_binding.cpp)
  target_link_libraries(NitroOnnxSessionTests PRIVATE NitroOnnxSession)
  target_include_directories(NitroOnnxSessionTests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
  add_test(NAME NitroOnnxSessionTests COMMAND NitroOnnxSessionTests)
endif()
