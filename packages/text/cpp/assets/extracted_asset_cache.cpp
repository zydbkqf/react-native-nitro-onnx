#include "assets/extracted_asset_cache.hpp"

#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <utility>

#include "TextErrors.hpp"
#include "assets/asset_file_ops.hpp"
#include "base/sha256.hpp"

namespace nitro::onnx::text::assets {

namespace fs = std::filesystem;

namespace {

bool olderThan(const fs::path& path, std::chrono::seconds minAge) {
  std::error_code ec;
  const auto stamp = fs::last_write_time(path, ec);
  if (ec) return false;
  const auto age = fs::file_time_type::clock::now() - stamp;
  return age >= std::chrono::duration_cast<fs::file_time_type::duration>(minAge);
}

}  // namespace

ExtractedAssetCache::ExtractedAssetCache(AssetManifest manifest, std::string root,
                                         std::shared_ptr<const AssetSource> source, bool verify)
    : manifest_(std::move(manifest)), root_(std::move(root)), source_(std::move(source)), verify_(verify) {
  if (root_.empty()) {
    throw TextException(TextErrorCode::ConfigInvalid, "ExtractedAssetCache needs a non-empty root");
  }
  if (source_ == nullptr) {
    throw TextException(TextErrorCode::ConfigInvalid, "ExtractedAssetCache needs an asset source");
  }
}

std::string ExtractedAssetCache::directoryForUnit(const AssetUnit& unit) {
  const std::lock_guard<std::mutex> lock(mutex_);
  const auto cached = directories_.find(unit.unit);
  if (cached != directories_.end()) return cached->second;

  // Sorted by path, not by the composed "path:sha256" line: with paths that are
  // prefixes of each other, keying the sort on the composed string orders by the
  // digest after the colon. Paths are unique across the manifest, so path order
  // alone is unambiguous.
  std::vector<std::pair<std::string, std::string>> entries;
  entries.reserve(unit.files.size());
  for (const AssetFile& file : unit.files) entries.emplace_back(file.path, file.sha256);
  std::sort(entries.begin(), entries.end(),
            [](const auto& left, const auto& right) { return left.first < right.first; });

  std::string joined;
  for (const auto& [path, sha] : entries) {
    joined += path;
    joined.push_back(':');
    joined += sha;
    joined.push_back('\n');
  }

  const std::string key = sha256Hex(joined).substr(0, 16);
  const std::string directory = joinAssetRoot(root_, unit.unit + "-" + key);
  directories_.emplace(unit.unit, directory);
  return directory;
}

std::string ExtractedAssetCache::targetFor(const AssetUnit& unit, const AssetFile& file) {
  // The manifest path is kept verbatim under the unit directory, so a consumer can
  // rebuild any path from the manifest without knowing the cache layout.
  return joinAssetRoot(directoryForUnit(unit), file.path);
}

std::shared_ptr<std::mutex> ExtractedAssetCache::lockFor(const std::string& target) {
  const std::lock_guard<std::mutex> lock(mutex_);
  auto& slot = locks_[target];
  if (slot == nullptr) slot = std::make_shared<std::mutex>();
  return slot;
}

std::optional<ExtractedAssetCache::Stamp> ExtractedAssetCache::stampOnDisk(const std::string& target) const {
  std::error_code ec;
  if (!fs::is_regular_file(target, ec) || ec) return std::nullopt;
  const std::uint64_t bytes = fs::file_size(target, ec);
  if (ec) return std::nullopt;
  const auto written = fs::last_write_time(target, ec);
  if (ec) return std::nullopt;
  // rep is __int128 on Android libc++; the value is nanoseconds since the epoch,
  // so narrowing to int64 keeps every representable file time and makes the
  // comparison below an ordinary integer one.
  return Stamp{bytes, static_cast<std::int64_t>(written.time_since_epoch().count())};
}

bool ExtractedAssetCache::isStillVerified(const std::string& target, const AssetFile& file) {
  if (!verify_) return false;
  Stamp expected;
  {
    const std::lock_guard<std::mutex> lock(mutex_);
    const auto it = verified_.find(target);
    if (it == verified_.end()) return false;
    expected = it->second;
  }
  if (expected.bytes != file.bytes) return false;
  // The file must still be there and unchanged. A hit is a cheap stat, not an
  // unconditional "true": otherwise a deleted or overwritten dictionary would be
  // handed out for the rest of the process.
  const std::optional<Stamp> actual = stampOnDisk(target);
  return actual.has_value() && actual->bytes == expected.bytes && actual->written == expected.written;
}

void ExtractedAssetCache::markVerified(const std::string& target) {
  const std::optional<Stamp> stamp = stampOnDisk(target);
  if (!stamp.has_value()) return;
  const std::lock_guard<std::mutex> lock(mutex_);
  verified_[target] = *stamp;
}

void ExtractedAssetCache::forgetVerified(const std::string& target) {
  const std::lock_guard<std::mutex> lock(mutex_);
  verified_.erase(target);
}

bool ExtractedAssetCache::matchesOnDisk(const AssetFile& file, const std::string& target) const {
  std::error_code ec;
  if (!fs::is_regular_file(target, ec) || ec) return false;
  if (fs::file_size(target, ec) != file.bytes || ec) return false;

  // Size alone is enough to *reject*, never enough to accept: a truncated file is
  // the common interruption, and a same-size different file is what a half-applied
  // update looks like.
  if (!verify_) return true;

  std::ifstream stream(target, std::ios::binary);
  if (!stream) return false;
  std::array<char, detail::kCopyChunk> buffer{};
  Sha256 hasher;
  while (true) {
    stream.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
    const auto read = static_cast<std::size_t>(stream.gcount());
    if (read != 0) hasher.update(std::string_view(buffer.data(), read));
    if (read < buffer.size()) break;
  }
  if (stream.bad()) return false;
  return hasher.hexDigest() == file.sha256;
}

AssetHandle ExtractedAssetCache::resolve(const std::string& logicalPath) {
  const AssetFile* file = manifest_.file(logicalPath);
  if (file == nullptr) {
    throw TextException(TextErrorCode::AssetNotFound, "\"" + logicalPath + "\" is not in the asset manifest");
  }
  const AssetUnit* unit = manifest_.ownerOf(logicalPath);
  if (unit == nullptr) {
    // Unreachable while the manifest indexes both maps in the same pass, but a
    // resolver that returned a path built from a null unit would be a crash far
    // from here.
    throw TextException(TextErrorCode::ConfigInvalid, "manifest indexes \"" + logicalPath + "\" without an owner unit");
  }

  extractIfNeeded(*unit, *file);

  AssetHandle handle;
  handle.storage_ = AssetStorage::ExtractedFile;
  handle.file_ = *file;
  handle.filePath_ = targetFor(*unit, *file);
  return handle;
}

std::string ExtractedAssetCache::unitDirectory(std::string_view unitId) {
  const AssetUnit* unit = manifest_.unit(unitId);
  if (unit == nullptr) {
    throw TextException(TextErrorCode::AssetNotFound, "unit \"" + std::string(unitId) + "\" is not in the asset manifest");
  }
  for (const AssetFile& file : unit->files) extractIfNeeded(*unit, file);
  return directoryForUnit(*unit);
}

void ExtractedAssetCache::invalidate() {
  const std::lock_guard<std::mutex> lock(mutex_);
  verified_.clear();
}

void ExtractedAssetCache::extractIfNeeded(const AssetUnit& unit, const AssetFile& file) {
  const std::string target = targetFor(unit, file);
  // Held for the whole check-then-extract sequence: two threads that both see a
  // missing file would both extract, and the second would replace bytes the first
  // may already be reading from.
  const std::shared_ptr<std::mutex> lock = lockFor(target);
  const std::lock_guard<std::mutex> guard(*lock);

  if (isStillVerified(target, file)) return;
  // Either never verified in this process, or the target moved under us (deleted,
  // truncated, rewritten). Drop the stale stamp before deciding what to do, so a
  // failed re-extraction cannot leave the path looking verified.
  forgetVerified(target);
  if (matchesOnDisk(file, target)) {
    markVerified(target);
    return;
  }
  writeExtracted(unit, file, target);
  markVerified(target);
}

void ExtractedAssetCache::writeExtracted(const AssetUnit& unit, const AssetFile& file, const std::string& target) {
  (void)unit;
  std::error_code ec;
  const fs::path parent = fs::path(target).parent_path();
  fs::create_directories(parent, ec);
  if (ec) detail::failExtraction("cannot create " + parent.string() + ": " + ec.message());

  // The source is opened before the temp file exists: if the packaged asset is
  // missing, nothing is created on disk at all.
  std::unique_ptr<AssetStream> input = source_->open(file.path);
  detail::writeAtomically(*input, target, &file);
}

std::size_t ExtractedAssetCache::purgeObsolete(std::chrono::seconds minAge) {
  std::error_code ec;
  if (!fs::is_directory(root_, ec)) return 0;

  std::set<std::string, std::less<>> current;
  for (const AssetUnit& unit : manifest_.units()) {
    current.insert(fs::path(directoryForUnit(unit)).filename().string());
  }

  std::size_t removed = 0;
  std::vector<fs::directory_entry> entries;
  for (const auto& entry : fs::directory_iterator(root_, ec)) entries.push_back(entry);

  for (const fs::directory_entry& entry : entries) {
    const std::string name = entry.path().filename().string();
    if (!entry.is_directory(ec)) continue;
    if (current.count(name) != 0) {
      // Still used, but a previous crash may have left temp files inside it.
      for (const auto& inner : fs::recursive_directory_iterator(entry.path(), ec)) {
        const std::string innerName = inner.path().filename().string();
        if (innerName.rfind(".tmp-", 0) == 0 && olderThan(inner.path(), minAge)) {
          std::error_code removeEc;
          fs::remove(inner.path(), removeEc);
        }
      }
      continue;
    }
    // Not named by this manifest. The age check is what keeps this safe when two
    // processes share the cache: a directory written moments ago may belong to a
    // process that started with a different manifest and is still running.
    if (!olderThan(entry.path(), minAge)) continue;
    std::error_code removeEc;
    fs::remove_all(entry.path(), removeEc);
    if (!removeEc) ++removed;
  }
  return removed;
}

}  // namespace nitro::onnx::text::assets