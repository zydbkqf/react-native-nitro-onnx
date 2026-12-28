// POSIX / host reference leaf. The Android and Apple platform leaves replace
// this translation unit in their own builds to resolve bundle / asset /
// resource roots and materialize packaged directories into the session-private
// cache (§5.3). This build only serves absolute roots for host / desktop
// validation and tests.
#include "platform/package_loader.hpp"

#include <filesystem>
#include <memory>
#include <system_error>
#include <utility>

#include "TabularErrors.hpp"
#include "package/assembler.hpp"
#include "package/path_safety.hpp"
#include "platform/absolute_file.hpp"
#include "platform/cache_root.hpp"
#include "platform/materialized_dir.hpp"

namespace nitro::onnx::tabular::platform {

std::shared_ptr<engine::ITimezoneProvider> makeTimezoneProvider(const std::string& ianaId) {
  // Host / headless build uses the embedded fixed-version tzdb subset (§5.6); a
  // zone outside the subset returns null and the loader raises
  // TIMEZONE_UNSUPPORTED rather than falling back to UTC.
  return engine::makeTzdbProvider(ianaId);
}

std::string detail::resolvePlatformCacheRoot() {
  std::error_code ec;
  const std::string root = std::filesystem::temp_directory_path(ec).string();
  if (ec || root.empty()) {
    throw TabularException(TabularErrorCode::ModelLoadFailed, "no writable cache root");
  }
  return root;
}

namespace {

std::string resolveRoot(const std::string& base, const std::string& modelPath) {
  if (base == "absolute") {
    std::error_code ec;
    if (!std::filesystem::is_directory(modelPath, ec)) {
      throw TabularException(TabularErrorCode::AssetMissing,
                             "model package directory not found: " + modelPath);
    }
    return modelPath;
  }
  // bundle (iOS) / asset (Android) / resource roots are resolved by the platform
  // leaves; this reference build has no packaged resource access.
  throw TabularException(TabularErrorCode::ConfigInvalid,
                         "base '" + base + "' is not supported in this platform build");
}

}  // namespace

LoadedPackage loadPackage(const std::string& modelPath, const std::string& modelBase,
                         const std::optional<std::string>& provider,
                         const std::optional<package::ExternalSchema>& externalSchema,
                         const std::optional<std::unordered_map<std::string, std::string>>& providerOptions,
                         const std::optional<std::string>& profilingPrefix) {
  const std::string root = resolveRoot(modelBase, modelPath);
  auto dir = MaterializedDir::create(writableCacheRoot());
  const auto profPrefix = resolveProfilingPrefix(profilingPrefix);

  // Absolute packages sit in a writable directory: each asset is staged into the
  // session-private immutable copy before verification (§5.4 TOCTOU). The reader
  // still returns the byte snapshot so the session builds from those bytes; the
  // staged copy backs any later consumer that needs a real path.
  package::PackageReader reader = [root, dir](const std::string& relPath) {
    package::requireSafePackagePath(relPath);
    const std::string contained = requireContainedPath(root, relPath);
    const std::string bytes = readAbsoluteFile(contained, relPath);
    dir->materialize(relPath, bytes);
    return bytes;
  };

  auto result = package::assemble(reader, externalSchema, provider, providerOptions, profPrefix);
  attachTimezoneProvider(result);
  result.model.materializedDir = dir;
  return result;
}

}  // namespace nitro::onnx::tabular::platform
