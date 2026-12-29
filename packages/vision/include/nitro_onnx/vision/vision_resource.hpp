#pragma once

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "nitro_onnx/vision/export.hpp"

namespace nitro_onnx::vision::platform {

namespace {

// A relative profiling prefix is a bare file-name fragment, not a subpath:
// no directory separators, and not a "." / ".." segment. Absolute prefixes
// (leading '/') pass through untouched; the caller owns that path. No parent
// directory is created - the trace lives under the writable root.
bool isValidRelativeProfilingPrefix(const std::string& name) {
  if (name.empty() || name == "." || name == "..") {
    return false;
  }
  for (const char c : name) {
    if (c == '/' || c == '\\') {
      return false;
    }
  }
  return true;
}

}  // namespace

// Reads a packaged model or image resource. An absolute path (leading '/') is
// read straight from the filesystem; a relative name is resolved against the
// app bundle (iOS main bundle, Android assets). Throws std::runtime_error when
// the resource cannot be opened or is empty.
NITRO_ONNX_VISION_API std::vector<std::uint8_t> readAppResource(const std::string& path);

// Writable root for diagnostic session material. Apple tmp, Android cacheDir,
// POSIX system temp; empty when the platform cannot resolve one.
NITRO_ONNX_VISION_API std::string writableTempRoot();

// Resolve a requested profiling prefix. `path` holds the resolved writable
// prefix (empty when profiling stays off); `unavailable` distinguishes
// "profiling was not requested" from "a prefix was requested but the platform
// could not resolve a writable root, so profiling was kept off".
struct ResolvedProfilingPrefix {
  std::optional<std::string> path;
  bool unavailable = false;
};

// Resolve a profiling trace prefix against the writable root. An absolute path
// passes through unchanged; a relative name is a bare file-name fragment joined
// under the root (no subdirectories, no "."/".." segments; no parent directory
// is created). An empty or absent name returns an empty prefix (profiling
// disabled). An illegal relative prefix throws rather than being spliced.
inline ResolvedProfilingPrefix resolveProfilingPrefix(const std::optional<std::string>& name) {
  if (!name.has_value() || name->empty()) {
    return {};
  }
  if (name->front() == '/') {
    return {*name, false};
  }
  if (!isValidRelativeProfilingPrefix(*name)) {
    throw std::runtime_error("profiling prefix must be a bare file name, not a relative path: " + *name);
  }
  const std::string root = writableTempRoot();
  if (root.empty()) {
    return {std::nullopt, true};
  }
  return {root + "/" + *name, false};
}

#if defined(__ANDROID__)
// Hands the JVM over during JNI_OnLoad so the AAssetManager can be resolved
// lazily off the Application on the first read.
NITRO_ONNX_VISION_API void initializeAndroid(void* javaVm);
#endif

}  // namespace nitro_onnx::vision::platform
