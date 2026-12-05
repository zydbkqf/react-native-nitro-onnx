#pragma once

#include <cstring>

#if defined(__ANDROID__)
#include <android/log.h>
#endif

#include "nitro_onnx/core/native_api_version.hpp"

namespace nitro_onnx::core {

// Consumers that link libNitroOnnxCore.so instead of compiling core sources no
// longer share headers at build time, so a stale .so under node_modules can only
// be caught here: the consumer bakes the version it built against, the loaded
// library reports its own. Consumers set this from core's package.json in their
// CMake configure (`cmake/native_version.cmake`); without it the check is a no-op,
// which is the right answer when headers and .so come from the same tree.
#if defined(NITRO_ONNX_CORE_EXPECTED_VERSION)
inline constexpr const char* kExpectedApiVersion = NITRO_ONNX_CORE_EXPECTED_VERSION;
#else
inline constexpr const char* kExpectedApiVersion = nullptr;
#endif

// Compares an arbitrary expectation with the library that was actually loaded.
// Null means "no expectation", which always matches.
inline bool apiVersionMatches(const char* expected) noexcept {
  if (expected == nullptr) {
    return true;
  }
  const char* loaded = nativeApiVersion();
  return loaded != nullptr && std::strcmp(expected, loaded) == 0;
}

// True when the headers this binary was compiled against and the library the
// loader resolved agree. A mismatch means two copies of the package resolved
// differently, not a compatible pair.
inline bool apiVersionCompatible() noexcept {
  if constexpr (kExpectedApiVersion == nullptr) {
    return true;
  } else {
    return apiVersionMatches(kExpectedApiVersion);
  }
}

#if defined(__ANDROID__)
// Load-time guard for JNI_OnLoad, which must turn a false return into JNI_ERR:
// a mismatch is not a warning, it means objects this binary allocated with one
// library's layout are about to be passed to another. A debug build traps as
// well, so it fails at the point of the mistake instead of in a later call.
inline bool assertApiVersion(const char* tag) noexcept {
  if (apiVersionCompatible()) {
    return true;
  }
  const char* loaded = nativeApiVersion();
  __android_log_print(ANDROID_LOG_ERROR, tag,
                      "libNitroOnnxCore.so reports native API %s, this binary was built for %s; "
                      "two copies of @react-native-nitro-onnx/core resolved in node_modules",
                      loaded == nullptr ? "(none)" : loaded,
                      kExpectedApiVersion == nullptr ? "(unspecified)" : kExpectedApiVersion);
#ifndef NDEBUG
  __builtin_trap();
#endif
  return false;
}
#endif

}  // namespace nitro_onnx::core
