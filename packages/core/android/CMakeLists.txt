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

# Included, not added as a subdirectory. AGP reads android_gradle_build.json and
# publishes the libraries whose target name matches the prefab module; a target
# defined in a subdirectory is keyed "NitroOnnxCore::@<hash>", the match fails,
# and the module ships an empty export list — a consumer then links nothing and
# fails with undefined nitro_onnx::core::* symbols. This module still only
# chooses the library type and points at the runtime Gradle resolved: the source
# list stays in the package's own cmake/nitro_onnx_core_target.cmake.
include("${CMAKE_CURRENT_SOURCE_DIR}/../cmake/nitro_onnx_core_target.cmake")
