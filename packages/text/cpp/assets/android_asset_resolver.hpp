#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include "assets/asset_manifest.hpp"
#include "assets/asset_resolver.hpp"

#if defined(__ANDROID__)
struct AAssetManager;
#endif

namespace nitro::onnx::text::assets {

#if defined(__ANDROID__)

// Android entry point: APK assets have no filesystem path, so this resolver
// extracts them into `cacheRoot` (normally the app cache dir) and hands out the
// extracted path. The extraction rules - temp file, fsync, atomic rename, reuse,
// purge - live in ExtractedAssetCache, which is platform-free and tested on a
// desktop; this function only supplies the AAssetManager-backed source.
//
// `assetPrefix` is prepended to the manifest path when looking the asset up in
// the APK, for builds that package the tree under a folder of their own (for
// example "nitro-text/"). The manifest path itself never changes.
std::unique_ptr<AssetResolver> makeAndroidAssetResolver(AssetManifest manifest, AAssetManager* manager,
                                                        std::string cacheRoot, std::string assetPrefix = {},
                                                        bool verify = true);

// The same source on its own, for callers that materialise assets the manifest does
// not describe (`MaterializedAssets`). Kept here so the AAssetManager dependency
// stays in one file.
class AssetSource;
std::shared_ptr<const AssetSource> makeAndroidAssetSource(AAssetManager* manager, std::string assetPrefix = {});

#endif

}  // namespace nitro::onnx::text::assets