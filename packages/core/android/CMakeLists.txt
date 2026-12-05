cmake_minimum_required(VERSION 3.22.1)
project(NitroOnnxCoreAndroid LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Android ships core as a shared library: the process must end up with a single
# Environment, a single execution-provider registry and one session gate shared
# by vision and text. FORCE because a re-configure must not flip it back to
# STATIC and silently reintroduce the per-package copies.
set(NITRO_ONNX_CORE_LIBRARY_TYPE SHARED CACHE STRING "" FORCE)

set(NITRO_ONNX_ORT_INCLUDE_DIR
    "${CMAKE_CURRENT_SOURCE_DIR}/../thirdparty/onnxruntime/include"
    CACHE PATH "" FORCE)

# The package's own CMakeLists is the single source list; this module only
# chooses the library type and points at the runtime Gradle resolved.
add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/.." "${CMAKE_CURRENT_BINARY_DIR}/core")
