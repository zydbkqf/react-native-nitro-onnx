// Android platform leaf. Packaged assets are reached through an AAssetManager
// resolved from Application#getAssets() (see android_environment.*). The model
// session is built from bytes, so an APK asset is read straight into memory;
// the session-private MaterializedDir stages an immutable copy only for an
// absolute (writable) package, to close the TOCTOU window (§5.3 / §5.4).
//
//   - absolute: filesystem directory, the M1 reference path used by host tests.
//   - asset / bundle / resource: APK assets under the package sub-path. Android
//     has one asset root, so the three spellings resolve to the same reader.

#include <android/asset_manager.h>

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
#include "platform/android_environment.hpp"
#include "platform/cache_root.hpp"
#include "platform/materialized_dir.hpp"
#include "platform/package_loader.hpp"

namespace nitro::onnx::tabular::platform {


std::shared_ptr<engine::ITimezoneProvider> makeTimezoneProvider(const std::string& ianaId) {
  // Provider over the fixed-version embedded tzdb subset (§5.6); the Android
  // system TimeZone/Calendar is not used for zone rules, so both ends share the
  // same rule set. A zone absent from the subset returns null and the loader
  // raises TIMEZONE_UNSUPPORTED rather than falling back to UTC.
  return engine::makeTzdbProvider(ianaId);
}

std::string detail::resolvePlatformCacheRoot() {
  const std::string root = androidCacheDirectory();
  if (root.empty()) {
    throw TabularException(TabularErrorCode::ModelLoadFailed, "no writable cache root");
  }
  return root;
}

namespace {

// Reads one APK asset identified by its full asset path (package root joined with
// the sanitized package-relative name). A missing asset reports ASSET_MISSING; a
// short / interrupted read reports MODEL_LOAD_FAILED.
std::string readAssetBytes(AAssetManager* manager, const std::string& assetPath, const std::string& what) {
  AAsset* asset = AAssetManager_open(manager, assetPath.c_str(), AASSET_MODE_BUFFER);
  if (asset == nullptr) {
    throw TabularException(TabularErrorCode::AssetMissing, "APK asset not found: " + assetPath);
  }

  const off_t length = AAsset_getLength(asset);
  if (length < 0) {
    AAsset_close(asset);
    throw TabularException(TabularErrorCode::ModelLoadFailed, "cannot size APK asset " + assetPath);
  }

  std::string bytes;
  bytes.resize(static_cast<size_t>(length));
  std::size_t total = 0;
  while (total < static_cast<std::size_t>(length)) {
    const int read = AAsset_read(asset, &bytes[total], static_cast<size_t>(length) - total);
    if (read < 0) {
      AAsset_close(asset);
      throw TabularException(TabularErrorCode::ModelLoadFailed, "failed to read APK asset " + what);
    }
    total += static_cast<std::size_t>(read);
  }
  AAsset_close(asset);
  return bytes;
}

}  // namespace

LoadedPackage loadPackage(const std::string& modelPath, const std::string& modelBase,
                          const std::optional<std::string>& provider,
                          const std::optional<package::ExternalSchema>& externalSchema,
                          const std::optional<std::unordered_map<std::string, std::string>>& providerOptions,
                          const std::optional<std::string>& profilingPrefix) {
  auto dir = MaterializedDir::create(writableCacheRoot());
  const auto profPrefix = resolveProfilingPrefix(profilingPrefix);

  if (modelBase == "absolute") {
    std::error_code ec;
    if (!std::filesystem::is_directory(modelPath, ec)) {
      throw TabularException(TabularErrorCode::AssetMissing,
                             "model package directory not found: " + modelPath);
    }

    // Writable external directory: stage an immutable session copy per asset
    // before verification (§5.4 TOCTOU).
    package::PackageReader reader = [modelPath, dir](const std::string& relPath) {
      package::requireSafePackagePath(relPath);
      const std::string contained = requireContainedPath(modelPath, relPath);
      const std::string bytes = readAbsoluteFile(contained, relPath);
      dir->materialize(relPath, bytes);
      return bytes;
    };
    auto result = package::assemble(reader, externalSchema, provider, providerOptions, profPrefix);
    attachTimezoneProvider(result);
    result.model.materializedDir = dir;
    return result;
  }

  if (modelBase == "asset" || modelBase == "bundle" || modelBase == "resource") {
    AAssetManager* manager = androidAssetManager();
    if (manager == nullptr) {
      throw TabularException(TabularErrorCode::ConfigInvalid,
                             "android asset source needs an AAssetManager (JNI_OnLoad never ran?)");
    }

    // APK assets are packaged read-only: the byte snapshot is the verified
    // copy, so no on-disk staging is needed on this path.
    package::PackageReader reader = [manager, modelPath](const std::string& relPath) {
      package::requireSafePackagePath(relPath);
      const std::string assetPath = joinRoot(modelPath, relPath);
      return readAssetBytes(manager, assetPath, relPath);
    };
    auto result = package::assemble(reader, externalSchema, provider, providerOptions, profPrefix);
    attachTimezoneProvider(result);
    result.model.materializedDir = dir;
    return result;
  }

  throw TabularException(TabularErrorCode::ConfigInvalid, "unknown model base '" + modelBase + "'");
}

}  // namespace nitro::onnx::tabular::platform
