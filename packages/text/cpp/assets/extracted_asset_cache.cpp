#include "assets/extracted_asset_cache.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <utility>

#include "TextErrors.hpp"
#include "base/sha256.hpp"

namespace nitro::onnx::text::assets {

namespace fs = std::filesystem;

namespace {

constexpr std::size_t kCopyChunk = 64 * 1024;

std::atomic<unsigned long> gTempCounter{0};

[[noreturn]] void failExtraction(const std::string& detail) {
  // The prefix is part of the contract, not decoration: a full cache directory or
  // a vanished source is worth retrying, and the JS layer decides that by string
  // match on the code's recoverability, which this suffix spells out.
  throw TextException(TextErrorCode::AssetExtractFailed, "failed-retryable: " + detail);
}

class FileDescriptor {
 public:
  explicit FileDescriptor(int fd) : fd_(fd) {}
  ~FileDescriptor() {
    if (fd_ >= 0) ::close(fd_);
  }
  FileDescriptor(const FileDescriptor&) = delete;
  FileDescriptor& operator=(const FileDescriptor&) = delete;
  int get() const { return fd_; }
  void close() {
    if (fd_ >= 0) {
      ::close(fd_);
      fd_ = -1;
    }
  }

 private:
  int fd_;
};

// Unlinks the temporary file unless the extraction committed. Keeping this in a
// destructor is what makes "no half-written dictionary on disk" true on every
// error path, including an exception thrown by the source stream.
class TemporaryFile {
 public:
  explicit TemporaryFile(std::string path) : path_(std::move(path)) {}
  ~TemporaryFile() {
    if (!committed_ && !path_.empty()) ::unlink(path_.c_str());
  }
  TemporaryFile(const TemporaryFile&) = delete;
  TemporaryFile& operator=(const TemporaryFile&) = delete;
  const std::string& path() const { return path_; }
  void commit() { committed_ = true; }

 private:
  std::string path_;
  bool committed_ = false;
};

void writeAll(int fd, const char* data, std::size_t size, const std::string& path) {
  std::size_t written = 0;
  while (written != size) {
    const ssize_t chunk = ::write(fd, data + written, size - written);
    if (chunk < 0) {
      if (errno == EINTR) continue;
      failExtraction("cannot write " + path + ": " + std::strerror(errno));
    }
    written += static_cast<std::size_t>(chunk);
  }
}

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
  // The manifest path is kept verbatim under the unit directory, so a consumer
  // can rebuild any path from the manifest without knowing the cache layout.
  return joinAssetRoot(directoryForUnit(unit), file.path);
}

std::shared_ptr<std::mutex> ExtractedAssetCache::lockFor(const std::string& target) {
  const std::lock_guard<std::mutex> lock(mutex_);
  auto& slot = locks_[target];
  if (slot == nullptr) slot = std::make_shared<std::mutex>();
  return slot;
}

bool ExtractedAssetCache::alreadyVerified(const std::string& target) {
  if (!verify_) return false;
  const std::lock_guard<std::mutex> lock(mutex_);
  return verified_.count(target) != 0;
}

void ExtractedAssetCache::markVerified(const std::string& target) {
  const std::lock_guard<std::mutex> lock(mutex_);
  verified_.insert(target);
}

bool ExtractedAssetCache::matchesOnDisk(const AssetFile& file, const std::string& target) const {
  std::error_code ec;
  if (!fs::is_regular_file(target, ec) || ec) return false;
  if (fs::file_size(target, ec) != file.bytes || ec) return false;

  // Size alone is enough to *reject*, never enough to accept: a truncated file
  // is the common interruption, and a same-size different file is what a
  // half-applied update looks like.
  if (!verify_) return true;

  std::ifstream stream(target, std::ios::binary);
  if (!stream) return false;
  std::array<char, kCopyChunk> buffer{};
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
    // resolver that returns a path built from a null unit would be a crash far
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

  if (alreadyVerified(target)) return;
  if (matchesOnDisk(file, target)) {
    markVerified(target);
    return;
  }
  writeExtracted(unit, file, target);
  markVerified(target);
}

void ExtractedAssetCache::writeExtracted(const AssetUnit& unit, const AssetFile& file, const std::string& target) {
  const fs::path targetPath(target);
  const std::string directory = targetPath.parent_path().string();

  std::error_code ec;
  fs::create_directories(directory, ec);
  if (ec) failExtraction("cannot create " + directory + ": " + ec.message());

  // The source is opened before the temp file exists: if the packaged asset is
  // missing, nothing is created on disk at all.
  std::unique_ptr<AssetStream> input = source_->open(file.path);

  const std::string temp =
      joinAssetRoot(directory, ".tmp-" + std::to_string(::getpid()) + "-" +
                                   std::to_string(gTempCounter.fetch_add(1) + 1) + "-" +
                                   targetPath.filename().string());
  TemporaryFile temporary(temp);

  FileDescriptor fd(::open(temp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644));
  if (fd.get() < 0) failExtraction("cannot create " + temp + ": " + std::strerror(errno));

  std::array<char, kCopyChunk> buffer{};
  Sha256 hasher;
  std::uint64_t total = 0;
  while (true) {
    const std::size_t read = input->read(buffer.data(), buffer.size());
    if (read == 0) break;
    total += static_cast<std::uint64_t>(read);
    if (total > file.bytes) {
      throw TextException(TextErrorCode::AssetIntegrityMismatch,
                          "source for \"" + file.path + "\" is longer than the manifest's " +
                              std::to_string(file.bytes) + " bytes");
    }
    hasher.update(std::string_view(buffer.data(), read));
    writeAll(fd.get(), buffer.data(), read, temp);
  }

  // fsync before rename: rename makes the *name* atomic, not the contents. Without
  // this a power cut can leave a complete-looking name over unwritten blocks.
  if (::fsync(fd.get()) != 0) failExtraction("cannot flush " + temp + ": " + std::strerror(errno));
  fd.close();

  if (total != file.bytes) {
    throw TextException(TextErrorCode::AssetIntegrityMismatch,
                        "source for \"" + file.path + "\" is " + std::to_string(total) +
                            " bytes, manifest says " + std::to_string(file.bytes));
  }
  const std::string digest = hasher.hexDigest();
  if (digest != file.sha256) {
    throw TextException(TextErrorCode::AssetIntegrityMismatch,
                        "sha256 mismatch for \"" + file.path + "\": expected " + file.sha256 + ", got " + digest);
  }

  if (::rename(temp.c_str(), target.c_str()) != 0) {
    failExtraction("cannot rename " + temp + " to " + target + ": " + std::strerror(errno));
  }
  temporary.commit();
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