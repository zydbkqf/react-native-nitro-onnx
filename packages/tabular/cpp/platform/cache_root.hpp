#pragma once

#include <optional>
#include <string>

namespace nitro::onnx::tabular::platform {

// Inject the app cache directory from the native startup layer (the Android
// ReactPackage passes Context#getCacheDir(); Apple resolves internally). A
// non-empty value overrides the platform fallback. The JS layer never names a
// cache path.
void setWritableCacheRoot(const std::string& dir);

// Writable root for session materialization and diagnostic traces. Priority:
// injected directory > platform fallback. Throws ModelLoadFailed when neither
// resolves to a usable directory.
std::string writableCacheRoot();

// Resolve a diagnostic trace prefix against the writable root. An absolute path
// passes through unchanged; a relative name is a bare file-name fragment joined
// under the root (no subdirectories, no "."/".." segments; no parent directory
// is created). An empty or absent name returns "" (profiling disabled). An
// illegal relative prefix throws ConfigInvalid rather than being spliced.
std::optional<std::string> resolveProfilingPrefix(const std::optional<std::string>& name);

namespace detail {

// Platform-specific resolver: Apple NSTemporaryDirectory(), Android
// Application#getCacheDir(), POSIX system temp. Throws ModelLoadFailed when it
// cannot resolve.
std::string resolvePlatformCacheRoot();

}  // namespace detail

}  // namespace nitro::onnx::tabular::platform
