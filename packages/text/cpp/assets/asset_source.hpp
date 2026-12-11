#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include "assets/asset_resolver.hpp"

namespace nitro::onnx::text::assets {

// Where packaged bytes come from, independent of how the platform stores them.
//
// The extraction cache needs exactly one thing from a platform: "open a stream
// for this manifest path". iOS gives a real file, Android gives an AAsset with
// no path at all. Keeping that difference behind one method is what makes the
// extraction logic testable on a desktop instead of only on a device - the part
// that is actually hard (temp file, rename, reuse, purge) never sees JNI.
class AssetSource {
 public:
  virtual ~AssetSource() = default;

  // `logicalPath` is a manifest path that already passed isSafeAssetPath().
  // Throws TextException(AssetNotFound, ...) when the platform has no such asset.
  virtual std::unique_ptr<AssetStream> open(const std::string& logicalPath) const = 0;

  // Size without reading. Only used to decide reuse for assets no manifest
  // describes, where there is no expected digest to compare against.
  // Throws TextException(AssetNotFound, ...) when the asset is not there.
  virtual std::uint64_t size(const std::string& logicalPath) const = 0;
};

// A directory holding the same tree the manifest describes: desktop installs,
// iOS bundles, and tests.
class FileAssetSource final : public AssetSource {
 public:
  explicit FileAssetSource(std::string root);

  std::unique_ptr<AssetStream> open(const std::string& logicalPath) const override;
  std::uint64_t size(const std::string& logicalPath) const override;

 private:
  std::string root_;
};

std::string joinAssetRoot(const std::string& root, const std::string& relative);

}  // namespace nitro::onnx::text::assets