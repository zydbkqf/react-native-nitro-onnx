#include "platform/cache_root.hpp"

#include <mutex>

#include "TabularErrors.hpp"
#include "platform/absolute_file.hpp"

namespace nitro::onnx::tabular::platform {

namespace {

std::mutex gRootMutex;
std::string gInjectedRoot;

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

void setWritableCacheRoot(const std::string& dir) {
  std::unique_lock lock(gRootMutex);
  gInjectedRoot = dir;
}

std::string writableCacheRoot() {
  {
    std::unique_lock lock(gRootMutex);
    if (!gInjectedRoot.empty()) {
      return gInjectedRoot;
    }
  }
  const std::string fallback = detail::resolvePlatformCacheRoot();
  if (fallback.empty()) {
    throw TabularException(TabularErrorCode::ModelLoadFailed, "no writable cache root");
  }
  return fallback;
}

std::optional<std::string> resolveProfilingPrefix(const std::optional<std::string>& name) {
  if (!name.has_value() || name->empty()) {
    return std::nullopt;
  }
  if (name->front() == '/') {
    return *name;
  }
  if (!isValidRelativeProfilingPrefix(*name)) {
    throw TabularException(TabularErrorCode::ConfigInvalid,
                           "profiling prefix must be a bare file name, not a relative path: " + *name);
  }
  return joinRoot(writableCacheRoot(), *name);
}

}  // namespace nitro::onnx::tabular::platform
