cmake_minimum_required(VERSION 3.16)
project(NitroOnnxCore LANGUAGES CXX)

# The target itself is defined in cmake/nitro_onnx_core_target.cmake, which
# android/CMakeLists.txt includes too: AGP only publishes targets defined in the
# module's own scope, and a target one subdirectory down loses its prefab export
# list. Included rather than added, so both entries agree on one definition.
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/nitro_onnx_core_target.cmake")
