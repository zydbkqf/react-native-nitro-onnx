#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "assets/asset_manifest.hpp"
#include "assets/asset_resolver.hpp"
#include "assets/asset_source.hpp"

namespace nitro::onnx::text::assets {

// Materialises APK-style assets into a directory tree that a native library can
// open by path. Android has no path for an APK asset, and cppjieba reads its
// dictionaries with ifstream, so "extract once, then hand out a path" is not an
// optimisation - it is the only way that consumer works there.
//
// Layout: <root>/<unit>-<key>/<manifest path>, one directory per unit. The unit
// id stays in the name so a bug report can be read without a hash table, and the
// key covers the file list so a changed dictionary lands in a *new* directory
// instead of overwriting one another process may be reading.
//
// The directory name is a cache key, not an identity. Every extracted file is
// still checked against its own size and sha256 from the manifest, so a key that
// was computed differently tomorrow costs one re-extraction - never a wrong
// dictionary. That is deliberate: making correctness depend on a derived name is
// how caches start returning stale bytes after a release.
//
// Writes land in a `.tmp-` file inside the target directory and are renamed into
// place, so a reader never sees a half-written dictionary: the target either
// does not exist or is complete. rename() is atomic on the same filesystem, and
// the temp file shares the directory with its target to guarantee that. A crash
// between write and rename leaves a temp file behind; purgeObsolete() removes
// those once they are old enough that no writer can still own them.
class ExtractedAssetCache final : public AssetResolver {
 public:
  // `root` is created on demand: the app cache directory on Android, a temp
  // directory in tests.
  ExtractedAssetCache(AssetManifest manifest, std::string root, std::shared_ptr<const AssetSource> source,
                      bool verify = true);

  // Throws AssetNotFound (not in the manifest, or the source has no such asset),
  // AssetIntegrityMismatch (source bytes disagree with the manifest),
  // AssetExtractFailed (cannot create directories, write, or rename).
  AssetHandle resolve(const std::string& logicalPath) override;

  // Extracts every file of `unitId` and returns the directory that mirrors the
  // unit. This is the entry point for libraries that take a base path rather
  // than a stream. It holds no lease, so call it while wiring the component up
  // rather than between resolves.
  std::string unitDirectory(std::string_view unitId);

  // Forgets which paths were already checked in this process, so the next
  // resolve() re-reads them from disk. Used by tests and by anything that
  // suspects the extracted tree was tampered with.
  void invalidate();

  // Removes (a) unit directories the current manifest no longer names and
  // (b) temp files left by an interrupted extraction, in both cases only when
  // they are older than `minAge`.
  //
  // Call at startup, before any resolve(). The age threshold is what makes this
  // safe when two processes share the cache directory: a directory in active use
  // is not a candidate yet, and the worst case for a process that has been
  // running longer than the threshold is a re-extraction on its next resolve,
  // not a wrong read. Returns how many directories were removed.
  std::size_t purgeObsolete(std::chrono::seconds minAge = std::chrono::minutes(60));

  const AssetManifest& manifest() const { return manifest_; }

 private:
  std::string directoryForUnit(const AssetUnit& unit);
  std::string targetFor(const AssetUnit& unit, const AssetFile& file);
  std::shared_ptr<std::mutex> lockFor(const std::string& target);
  void extractIfNeeded(const AssetUnit& unit, const AssetFile& file);
  void writeExtracted(const AssetUnit& unit, const AssetFile& file, const std::string& target);
  bool matchesOnDisk(const AssetFile& file, const std::string& target) const;

  // What "already verified" remembers: the size and modification time the file
  // had when it passed. A hit still stats the file, so a deleted or replaced
  // target is noticed instead of being served from the cache forever.
  //
  // The time point is kept as `file_time_type` itself. Narrowing its `rep` to a
  // fixed-width integer would describe a value the platform cannot necessarily
  // produce (libc++ on Android uses __int128 for it), and a comparison that only
  // works because the numbers happen to be small today is worse than no cast.
  struct Stamp {
    std::uint64_t bytes = 0;
    std::filesystem::file_time_type written{};
  };
  std::optional<Stamp> stampOnDisk(const std::string& target) const;
  bool isStillVerified(const std::string& target, const AssetFile& file);
  void markVerified(const std::string& target);
  void forgetVerified(const std::string& target);

  AssetManifest manifest_;
  std::string root_;
  std::shared_ptr<const AssetSource> source_;
  bool verify_ = true;

  std::mutex mutex_;
  // One mutex per target: two threads meeting the same dictionary must not both
  // write, while different units still extract in parallel.
  std::map<std::string, std::shared_ptr<std::mutex>, std::less<>> locks_;
  // Trust model, stated as an assumption rather than a guarantee: this cache owns
  // <root>, so a file that still has the size and mtime we wrote is assumed to
  // still hold our bytes. Nothing here defends against something that writes to
  // that directory on purpose:
  //   - a change that also restores size and mtime is invisible, because the
  //     digest is only recomputed when one of those two values moves;
  //   - a filesystem whose timestamps are coarse can hide a same-size rewrite
  //     inside one tick, for the same reason;
  //   - there is a window between the stat and the consumer's open() in which the
  //     file can be swapped, which only holding an open descriptor would close.
  // Callers that need integrity against a hostile writer must recompute the
  // digest, keep the descriptor, or not share the root. This class is a cache
  // over an app-private directory, not a signature check.
  std::map<std::string, Stamp, std::less<>> verified_;
  // Built once per unit: the directory name depends only on the manifest, which
  // cannot change under this object.
  std::map<std::string, std::string, std::less<>> directories_;
};

}  // namespace nitro::onnx::text::assets