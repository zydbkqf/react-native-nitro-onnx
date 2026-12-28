#include "platform/cache_root.hpp"

#include <mutex>

#include "TabularErrors.hpp"
#include "platform/absolute_file.hpp"

namespace nitro::onnx::tabular::platform {

namespace {

std::mutex gRootMutex;
std::string gInjectedRoot;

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
  return joinRoot(writableCacheRoot(), *name);
}

}  // namespace nitro::onnx::tabular::platform
