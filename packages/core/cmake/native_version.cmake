# Reads the native API version from core's package.json.
#
# Included by core itself and by consumers that compile core's ORT-free sources
# directly (vision's standalone build), so the version string has one source even
# when the CMake target is not shared.
file(READ "${CMAKE_CURRENT_LIST_DIR}/../package.json" _nitro_core_package_json)
string(REGEX MATCH "\"version\": \"([0-9]+[.][0-9]+[.][0-9]+)\"" _nitro_core_version_match
       "${_nitro_core_package_json}")
set(NITRO_ONNX_NATIVE_API_VERSION "${CMAKE_MATCH_1}")
if(NOT NITRO_ONNX_NATIVE_API_VERSION MATCHES "^[0-9]+[.][0-9]+[.][0-9]+$")
  message(FATAL_ERROR "could not read version from packages/core/package.json")
endif()
unset(_nitro_core_package_json)
unset(_nitro_core_version_match)
