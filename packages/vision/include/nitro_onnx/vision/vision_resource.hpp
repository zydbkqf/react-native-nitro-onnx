#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "nitro_onnx/vision/export.hpp"

namespace nitro_onnx::vision::platform {

// Reads a packaged model or image resource. An absolute path (leading '/') is
// read straight from the filesystem; a relative name is resolved against the
// app bundle (iOS main bundle, Android assets). Throws std::runtime_error when
// the resource cannot be opened or is empty.
NITRO_ONNX_VISION_API std::vector<std::uint8_t> readAppResource(const std::string& path);

// Writable root for diagnostic session material. Apple tmp, Android cacheDir,
// POSIX system temp; empty when the platform cannot resolve one.
NITRO_ONNX_VISION_API std::string writableTempRoot();

// Resolve a profiling trace prefix against the writable root. An absolute path
// passes through unchanged; a relative name joins under the root; an empty or
// absent name returns nullopt (profiling disabled).
inline std::optional<std::string> resolveProfilingPrefix(const std::optional<std::string>& name) {
  if (!name.has_value() || name->empty()) {
    return std::nullopt;
  }
  if (name->front() == '/') {
    return *name;
  }
  const std::string root = writableTempRoot();
  if (root.empty()) {
    return std::nullopt;
  }
  return root + "/" + *name;
}

#if defined(__ANDROID__)
// Hands the JVM over during JNI_OnLoad so the AAssetManager can be resolved
// lazily off the Application on the first read.
NITRO_ONNX_VISION_API void initializeAndroid(void* javaVm);
#endif

}  // namespace nitro_onnx::vision::platform
