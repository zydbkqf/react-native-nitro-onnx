#pragma once

// The native API version travels with the npm package version: every release of
// @react-native-nitro-onnx/core is a native API release, so a package pair that
// disagrees on this string is a package pair that was not installed together.
//
// CMake reads packages/core/package.json and exports the macro, so there is one
// source of truth. A build that forgets it fails to compile instead of shipping
// a version-less binary.
#if !defined(NITRO_ONNX_NATIVE_API_VERSION)
#error "NITRO_ONNX_NATIVE_API_VERSION is not defined; it comes from core's CMake (package.json version)"
#endif

namespace nitro_onnx::core {

// Compare against the value the other package was built with. Callers should
// fail fast with all three strings in the message rather than crash later on a
// struct layout that drifted.
inline constexpr const char* nativeApiVersion() noexcept {
  return NITRO_ONNX_NATIVE_API_VERSION;
}

}  // namespace nitro_onnx::core
