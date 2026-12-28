// Apple platform leaf (iOS / macOS): resolves the app-bundle model package
// directory and supplies a bundle reader. The bundle resource directory is the
// join point for package sub-paths (URLForResource: does not address nested
// directories), so the reader joins the bundle root with the sanitized
// package-relative name and reads the file bytes directly. §5.3 / §5.4 / §14.1.
//
// Android reaches packaged assets through an AAssetManager and lives in the
// sibling `.android.cpp` leaf; the POSIX host reference leaf is
// `package_loader.posix.cpp`.

#import <Foundation/Foundation.h>

#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <system_error>
#include <utility>

#include "TabularErrors.hpp"
#include "package/assembler.hpp"
#include "package/path_safety.hpp"
#include "platform/absolute_file.hpp"
#include "platform/cache_root.hpp"
#include "platform/materialized_dir.hpp"
#include "platform/package_loader.hpp"

namespace nitro::onnx::tabular::platform {

// The provider is built over the fixed-version embedded tzdb subset (§5.6); the
// device system calendar is not used for zone rules, so both ends share the same
// rule set. A zone absent from the subset returns null and the loader raises
// TIMEZONE_UNSUPPORTED rather than falling back to UTC.
std::shared_ptr<engine::ITimezoneProvider> makeTimezoneProvider(const std::string& ianaId) {
  return engine::makeTzdbProvider(ianaId);
}

std::string detail::resolvePlatformCacheRoot() {
  NSString* tmp = NSTemporaryDirectory();
  if (tmp == nil || tmp.UTF8String == nullptr || tmp.UTF8String[0] == '\0') {
    throw TabularException(TabularErrorCode::ModelLoadFailed, "no writable cache root");
  }
  return tmp.UTF8String;
}

namespace {

// Joins the main bundle's resource directory with the package sub-path and
// returns the absolute directory path. A trailing package sub-path such as
// "models/clf" is the model package root inside the bundle.
std::string bundleRoot(const std::string& sub) {
  NSString* resourcePath = [NSBundle mainBundle].resourcePath;
  if (sub.empty()) {
    return resourcePath.UTF8String;
  }
  NSString* name = [NSString stringWithUTF8String:sub.c_str()];
  if (name == nil) {
    throw TabularException(TabularErrorCode::ConfigInvalid,
                           "model package path is not valid UTF-8");
  }
  NSString* joined = [resourcePath stringByAppendingPathComponent:name];
  return joined.UTF8String;
}

std::string readFileBytes(const std::string& absPath, const std::string& what) {
  NSString* path = [NSString stringWithUTF8String:absPath.c_str()];
  if (path == nil) {
    throw TabularException(TabularErrorCode::ConfigInvalid,
                           "resource path is not valid UTF-8");
  }
  NSData* data = [NSData dataWithContentsOfFile:path];
  if (data == nil) {
    throw TabularException(TabularErrorCode::AssetMissing, what + " not found: " + absPath);
  }
  return std::string(static_cast<const char*>(data.bytes), data.length);
}

}  // namespace

LoadedPackage loadPackage(const std::string& modelPath, const std::string& modelBase,
                          const std::optional<std::string>& provider,
                          const std::optional<package::ExternalSchema>& externalSchema,
                          const std::optional<std::unordered_map<std::string, std::string>>& providerOptions,
                          const std::optional<std::string>& profilingPrefix) {
  std::string root;
  bool materialize = false;
  if (modelBase == "absolute") {
    std::error_code ec;
    if (!std::filesystem::is_directory(modelPath, ec)) {
      throw TabularException(TabularErrorCode::AssetMissing,
                             "model package directory not found: " + modelPath);
    }
    root = modelPath;
    // Writable external directory: stage an immutable session copy before
    // verification to close the TOCTOU window (§5.4).
    materialize = true;
  } else if (modelBase == "bundle" || modelBase == "resource") {
    root = bundleRoot(modelPath);
  } else if (modelBase == "asset") {
    throw TabularException(TabularErrorCode::ConfigInvalid,
                           "base 'asset' is Android-only; use 'bundle' on Apple");
  } else {
    throw TabularException(TabularErrorCode::ConfigInvalid,
                           "unknown model base '" + modelBase + "'");
  }

  auto dir = MaterializedDir::create(writableCacheRoot());
  const auto profPrefix = resolveProfilingPrefix(profilingPrefix);

  package::PackageReader reader = [root, dir, materialize](const std::string& relPath) {
    package::requireSafePackagePath(relPath);
    std::string absPath = joinRoot(root, relPath);
    if (materialize) absPath = requireContainedPath(root, relPath);
    const std::string bytes = readFileBytes(absPath, relPath);
    if (materialize) dir->materialize(relPath, bytes);
    return bytes;
  };

  auto result = package::assemble(reader, externalSchema, provider, providerOptions, profPrefix);
  attachTimezoneProvider(result);
  result.model.materializedDir = dir;
  return result;
}

}  // namespace nitro::onnx::tabular::platform
