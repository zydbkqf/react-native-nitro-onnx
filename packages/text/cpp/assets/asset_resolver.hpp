#pragma once

#include <cstddef>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include "assets/asset_manifest.hpp"

namespace nitro::onnx::text::assets {

// Where the bytes are, not where the path points. The distinction is the whole
// reason this layer exists: on iOS a bundle resource is a real file and every
// consumer opens it by path; on Android an APK asset has no path at all, so a
// path-based design compiles everywhere and fails on the last platform.
enum class AssetStorage {
  FilePath,       // already an ordinary file
  Memory,         // bytes only, for streaming consumers
  ExtractedFile,  // released into the sandbox by the resolver
};

const char* assetStorageName(AssetStorage storage);

// An input stream that owns its lease. Returning a bare std::istream* would
// allow the handle to die while the stream still points at its buffer - a
// use-after-free that shows up on Android and almost never on a desktop.
class AssetStream {
 public:
  virtual ~AssetStream() = default;
  // Returns 0 at end of input. Throws TextException(AssetNotFound, ...) when the
  // underlying file vanished between resolve() and read().
  virtual std::size_t read(void* destination, std::size_t size) = 0;
  std::string readAll();
};

// A move-only lease, not a value object. While a handle lives the underlying
// file is not cleaned up; the last lease returning only marks it collectable.
class AssetHandle {
 public:
  AssetHandle(AssetHandle&&) noexcept = default;
  AssetHandle& operator=(AssetHandle&&) noexcept = default;
  AssetHandle(const AssetHandle&) = delete;
  AssetHandle& operator=(const AssetHandle&) = delete;
  ~AssetHandle() = default;

  AssetStorage storage() const { return storage_; }
  // Valid for FilePath and ExtractedFile. Memory has no path and asking for one
  // is a programming error, not a runtime condition.
  const std::string& filePath() const;
  std::unique_ptr<AssetStream> open() const;

  // Expected identity, straight from the manifest. Callers log it instead of
  // re-deriving a hash.
  const AssetFile& file() const { return file_; }
  std::string describe() const;

  static AssetHandle fromMemory(AssetFile file, std::shared_ptr<const std::string> bytes);

 private:
  friend class RootedFileAssetResolver;
  friend class ExtractedAssetCache;
  AssetHandle() = default;

  AssetStorage storage_ = AssetStorage::FilePath;
  AssetFile file_;
  std::string filePath_;
  std::shared_ptr<const std::string> bytes_;
};

class AssetResolver {
 public:
  virtual ~AssetResolver() = default;
  // `logicalPath` is the manifest-relative POSIX path ("dict/jieba/hmm_model.utf8").
  // Throws TextException(AssetNotFound | AssetIntegrityMismatch | AssetExtractFailed).
  virtual AssetHandle resolve(const std::string& logicalPath) = 0;
};

// File-backed resolver: iOS resource bundle, desktop install tree, tests.
// Android uses the same manifest rules but releases into app storage first, so
// it gets its own implementation rather than a flag here.
//
// Trust boundary, stated because it is easy to read more into this class than it
// offers: verification happens once per absolute path and is then cached, which
// is correct only for a root that does not change under a running process (an
// app bundle, an install tree). It also verifies *before* handing out the path,
// so a file replaced between resolve() and the caller's open() is not caught.
// That is not a strong integrity guarantee for a mutable directory: anything
// user-updatable must call invalidate() or verify on every access, and a future
// downloaded-asset root must not reuse this cache policy by default.
class RootedFileAssetResolver final : public AssetResolver {
 public:
  RootedFileAssetResolver(AssetManifest manifest, std::string root, bool verify = true);

  AssetHandle resolve(const std::string& logicalPath) override;

  // Drops the "already verified" cache. Needed whenever the bytes under the root
  // may have changed, which for a bundle is "never" and for a test is "every
  // time you write a new file". Verification is a point-in-time check: it says
  // the bytes were right when resolved, not that they stay right.
  void invalidate();

  const AssetManifest& manifest() const { return manifest_; }

 private:
  void verifyOrThrow(const AssetFile& file, const std::string& absolutePath);

  AssetManifest manifest_;
  std::string root_;
  bool verify_ = true;
  std::mutex mutex_;
  std::set<std::string, std::less<>> verified_;
};

}  // namespace nitro::onnx::text::assets