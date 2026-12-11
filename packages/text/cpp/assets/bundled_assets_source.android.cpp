// Android: the assets are inside the APK and have no filesystem path, so the
// bundle is opened as an AAsset source and released into the app cache. The
// manifest itself also comes through that source, so "the manifest is unreadable"
// and "a dictionary is unreadable" fail through the same lookup - a manifest read
// from one place and files from another is how a build ends up shipping a
// manifest that describes a tree it does not contain.

#include "assets/bundled_assets.hpp"

#include <memory>
#include <string>

#include "TextErrors.hpp"
#include "assets/android_asset_resolver.hpp"
#include "assets/asset_source.hpp"
#include "assets/extracted_asset_cache.hpp"
#include "platform/TextResource.hpp"

namespace nitro::onnx::text::assets {

namespace {

// AGP places an asset source directory's contents at the APK asset root, so the
// manifest sits next to `dict/` rather than under an `assets/` folder the way it
// does in the repository. There is no "package root" to hand a rooted resolver
// here; that is the whole reason Android takes the extraction path.
constexpr const char* kManifestAsset = "assets-manifest.json";
// A subtree of its own, next to the one MaterializedAssets uses for assets no
// manifest describes, so each side can be purged by its own rule.
constexpr const char* kCacheLeaf = "/nni-text-assets";

}  // namespace

BundledSource openBundledSource() {
  BundledSource source;

  std::shared_ptr<const AssetSource> assets = platform::appAssetSource();
  if (assets == nullptr) {
    source.error = "the APK asset manager is unavailable (JNI_OnLoad never ran?)";
    return source;
  }

  std::string json;
  try {
    json = assets->open(kManifestAsset)->readAll();
  } catch (const TextException& error) {
    source.error = std::string("assets-manifest.json is not packaged: ") + error.what();
    return source;
  }

  try {
    auto manifest = std::make_shared<const AssetManifest>(AssetManifest::parse(json, "assets-manifest.json"));
    auto cache = std::make_shared<ExtractedAssetCache>(*manifest, platform::cacheDirectory() + kCacheLeaf, assets);
    // Startup, before any resolve(): removes unit directories this manifest no
    // longer names and temp files an interrupted extraction left behind. An age
    // threshold decides, so a directory another process is reading now is not a
    // candidate. A failure here must not stop the bundle from working - the next
    // resolve only loses the disk space.
    try {
      cache->purgeObsolete();
    } catch (const TextException&) {
    }
    source.ok = true;
    source.manifest = manifest;
    source.resolver = std::move(cache);
  } catch (const TextException& error) {
    source.error = error.what();
  }
  return source;
}

}  // namespace nitro::onnx::text::assets