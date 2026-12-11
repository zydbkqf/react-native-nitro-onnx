#include "assets/android_asset_resolver.hpp"

// An empty translation unit off Android. The header is included by a glob in the
// podspec, so this file has to compile on iOS even though it defines nothing
// there - the alternative (excluding it from the glob) breaks as soon as someone
// adds another platform.
#if defined(__ANDROID__)

#include <android/asset_manager.h>

#include <utility>

#include "TextErrors.hpp"
#include "assets/asset_source.hpp"
#include "assets/extracted_asset_cache.hpp"

namespace nitro::onnx::text::assets {

namespace {

class AAssetStream final : public AssetStream {
 public:
  AAssetStream(AAsset* asset, std::string path) : asset_(asset), path_(std::move(path)) {}
  ~AAssetStream() override {
    if (asset_ != nullptr) AAsset_close(asset_);
  }

  AAssetStream(const AAssetStream&) = delete;
  AAssetStream& operator=(const AAssetStream&) = delete;

  std::size_t read(void* destination, std::size_t size) override {
    // AASSET_MODE_STREAMING returns short reads on purpose; the caller loops until
    // zero. Negative means the asset was closed or the buffer is gone - the asset
    // is still in the APK, so this is "cannot read it now", not "not found".
    const int read = AAsset_read(asset_, destination, size);
    if (read < 0) {
      throw TextException(TextErrorCode::AssetExtractFailed, "failed-retryable: read failed on APK asset " + path_);
    }
    return static_cast<std::size_t>(read);
  }

 private:
  AAsset* asset_;
  std::string path_;
};

class AndroidAssetSource final : public AssetSource {
 public:
  AndroidAssetSource(AAssetManager* manager, std::string prefix)
      : manager_(manager), prefix_(std::move(prefix)) {}

  std::unique_ptr<AssetStream> open(const std::string& logicalPath) const override {
    const std::string path = prefix_ + logicalPath;
    AAsset* asset = AAssetManager_open(manager_, path.c_str(), AASSET_MODE_STREAMING);
    if (asset == nullptr) {
      throw TextException(TextErrorCode::AssetNotFound, "APK asset not found: " + path);
    }
    return std::make_unique<AAssetStream>(asset, path);
  }

 private:
  AAssetManager* manager_;
  std::string prefix_;
};

}  // namespace

std::unique_ptr<AssetResolver> makeAndroidAssetResolver(AssetManifest manifest, AAssetManager* manager,
                                                        std::string cacheRoot, std::string assetPrefix,
                                                        bool verify) {
  if (manager == nullptr) {
    // Reaching here means JNI_OnLoad never ran or Application#getAssets() returned
    // null: a wiring error, not a runtime condition.
    throw TextException(TextErrorCode::ConfigInvalid, "android asset resolver needs an AAssetManager");
  }
  auto source = std::make_shared<AndroidAssetSource>(manager, std::move(assetPrefix));
  return std::make_unique<ExtractedAssetCache>(std::move(manifest), std::move(cacheRoot), std::move(source), verify);
}

}  // namespace nitro::onnx::text::assets

#endif  // __ANDROID__