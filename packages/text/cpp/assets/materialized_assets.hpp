#pragma once

#include <chrono>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>

#include "assets/asset_source.hpp"

namespace nitro::onnx::text::assets {

// Extracts assets that no manifest describes: the `bundle:` / `asset:` paths a
// caller passes for its own dictionary or Hunspell files. The manifest knows
// nothing about them, so there is no expected digest.
//
// What this fixes compared with writing the bytes straight out of the APK:
//   - the file is published through a temp file and renamed, so a reader never
//     opens a half-written dictionary;
//   - the directory name is derived from the *whole* logical path, so "a/b" and
//     "a_b" cannot land on the same file (the old naming flattened separators);
//   - reuse is a size comparison instead of a fresh read of the whole asset.
//
// What it deliberately does not fix: a packaged asset that changes without
// changing size (an app update that swaps a dictionary) is served from the cache
// until the cache is cleared. There is nothing to compare against without reading
// the source on every start, which is exactly the cost this class exists to avoid.
// Anything that must survive an update correctly belongs in the manifest, where
// the digest makes reuse exact.
class MaterializedAssets {
 public:
  MaterializedAssets(std::string root, std::shared_ptr<const AssetSource> source);

  // Extracts on first use and returns a real path. Throws AssetNotFound when the
  // platform has no such asset, AssetExtractFailed when it cannot be written.
  std::string pathFor(const std::string& logicalPath);

  // Removes directories that have not been touched for `minAge`. Separate from the
  // manifest purge because the keep-set here is "whatever a caller asked for",
  // which nothing can enumerate.
  std::size_t purge(std::chrono::seconds minAge = std::chrono::hours(24 * 7));

 private:
  std::string directoryFor(const std::string& logicalPath) const;
  std::shared_ptr<std::mutex> lockFor(const std::string& logicalPath);

  std::string root_;
  std::shared_ptr<const AssetSource> source_;
  std::mutex mutex_;
  std::map<std::string, std::shared_ptr<std::mutex>, std::less<>> locks_;
};

}  // namespace nitro::onnx::text::assets