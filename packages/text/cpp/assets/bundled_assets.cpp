#include "assets/bundled_assets.hpp"

#include <memory>
#include <mutex>
#include <utility>

#include "TextErrors.hpp"
#include "assets/unit_verification.hpp"

namespace nitro::onnx::text::assets {

namespace {

constexpr const char* kNoBundle =
    "this build ships no text assets: pass the file path explicitly or install a bundle";

}  // namespace

struct BundledAssets::State {
  BundledSource source;
  std::once_flag once;

  void ensure() {
    std::call_once(once, [this] {
      try {
        source = openBundledSource();
      } catch (const TextException& error) {
        // A malformed manifest or an unreadable asset is still "no bundle" from
        // the caller's point of view: it cannot be used, and the components must
        // keep working when the host passes its own paths. The reason survives in
        // `error` so the failure message names the real cause.
        source = BundledSource{};
        source.error = error.what();
      }
    });
  }
};

BundledAssets::State& BundledAssets::state() {
  // Function-local static: constructed on first use, never destroyed before the
  // threads that use it are gone (see the class comment on why it is shared).
  static State instance;
  instance.ensure();
  return instance;
}

bool BundledAssets::available() { return state().source.ok && state().source.resolver != nullptr; }

const AssetManifest* BundledAssets::manifest() {
  const State& current = state();
  return current.source.ok ? current.source.manifest.get() : nullptr;
}

std::string BundledAssets::manifestDigest() {
  const AssetManifest* parsed = manifest();
  return parsed == nullptr ? std::string() : parsed->digest();
}

bool BundledAssets::declares(std::string_view logicalPath) {
  const AssetManifest* installed = manifest();
  return installed != nullptr && installed->ownerOf(logicalPath) != nullptr;
}

std::string BundledAssets::resolve(const std::string& logicalPath) {
  State& current = state();
  if (!current.source.ok || current.source.resolver == nullptr) {
    throw TextException(TextErrorCode::ConfigInvalid,
                        std::string(kNoBundle) + (current.source.error.empty() ? "" : (": " + current.source.error)));
  }
  // Every resolution is also the L3 observation `capabilities()` reports: the
  // unit either had the bytes it promised or it did not. Recording here rather
  // than in each component keeps the state honest for callers that resolve a
  // path for their own reasons.
  const AssetUnit* owner = current.source.manifest == nullptr ? nullptr : current.source.manifest->ownerOf(logicalPath);
  AssetHandle handle = [&]() {
    try {
      AssetHandle resolved = current.source.resolver->resolve(logicalPath);
      if (owner != nullptr) recordUnitVerified(owner->unit);
      return resolved;
    } catch (const TextException& error) {
      if (owner != nullptr) recordUnitFailure(owner->unit, error.code(), error.what());
      throw;
    }
  }();
  if (handle.storage() == AssetStorage::Memory) {
    // Memory storage cannot serve the only consumer of this API (cppjieba opens
    // files). Reaching here means a platform resolver was built wrong.
    throw TextException(TextErrorCode::AssetExtractFailed,
                        "asset resolved to memory, which cannot back a file path: " + logicalPath);
  }
  return handle.filePath();
}

BundledJieba BundledAssets::jieba() { return jieba(std::string_view()); }

BundledJieba BundledAssets::jieba(std::string_view userDictPath) {
  const AssetManifest* parsed = manifest();
  if (parsed == nullptr || !available()) {
    throw TextException(TextErrorCode::ConfigInvalid,
                        std::string(kNoBundle) + " (config.jieba was not given either)");
  }
  // Checked before resolving so the message names the packaging bug rather than
  // the symptom. The owning unit matters as much as the path: the same file could
  // be listed under a unit that the build is meant to be able to drop, and then
  // the default dictionary would start depending on something optional.
  for (const std::string_view path : {kBundledJiebaDictPath, kBundledJiebaHmmPath}) {
    const AssetUnit* owner = parsed->ownerOf(path);
    if (owner == nullptr) {
      throw TextException(TextErrorCode::ConfigInvalid,
                          "bundled manifest has no " + std::string(path) + " (unit " +
                              std::string(kBundledJiebaUnit) + "); the packaged assets are inconsistent");
    }
    if (owner->unit != kBundledJiebaUnit) {
      throw TextException(TextErrorCode::ConfigInvalid,
                          std::string(path) + " belongs to unit " + owner->unit + ", not " +
                              std::string(kBundledJiebaUnit) + "; the default Chinese dictionaries must be droppable "
                              "as one unit");
    }
  }

  BundledJieba paths;
  paths.dict = resolve(std::string(kBundledJiebaDictPath));
  paths.hmm = resolve(std::string(kBundledJiebaHmmPath));
  paths.userDict = userDictPath.empty() ? std::string() : resolve(std::string(userDictPath));
  return paths;
}

void BundledAssets::installForTesting(std::shared_ptr<const AssetManifest> manifest,
                                      std::shared_ptr<AssetResolver> resolver) {
  State& current = state();
  current.source = BundledSource{};
  if (resolver != nullptr && manifest != nullptr) {
    current.source.ok = true;
    current.source.manifest = std::move(manifest);
    current.source.resolver = std::move(resolver);
  } else {
    current.source.error = "test installed an empty source";
  }
}

void BundledAssets::resetForTesting() { installForTesting(nullptr, nullptr); }

}  // namespace nitro::onnx::text::assets