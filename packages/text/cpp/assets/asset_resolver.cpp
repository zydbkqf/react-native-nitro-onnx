#include "assets/asset_resolver.hpp"

#include <array>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <utility>

#include "TextErrors.hpp"
#include "base/sha256.hpp"

namespace nitro::onnx::text::assets {

namespace {

class FileAssetStream final : public AssetStream {
 public:
  explicit FileAssetStream(std::string path) : path_(std::move(path)), stream_(path_, std::ios::binary) {
    if (!stream_) {
      throw TextException(TextErrorCode::AssetNotFound, "cannot open \"" + path_ + "\" after resolve()");
    }
  }

  std::size_t read(void* destination, std::size_t size) override {
    stream_.read(static_cast<char*>(destination), static_cast<std::streamsize>(size));
    const auto read = static_cast<std::size_t>(stream_.gcount());
    if (read == 0 && stream_.bad()) {
      throw TextException(TextErrorCode::AssetNotFound, "read failed on \"" + path_ + "\"");
    }
    return read;
  }

 private:
  std::string path_;
  std::ifstream stream_;
};

class MemoryAssetStream final : public AssetStream {
 public:
  MemoryAssetStream(std::shared_ptr<const std::string> bytes, std::string name)
      : bytes_(std::move(bytes)), name_(std::move(name)) {}

  std::size_t read(void* destination, std::size_t size) override {
    const std::size_t available = bytes_->size() - offset_;
    const std::size_t take = size < available ? size : available;
    if (take != 0) {
      std::memcpy(destination, bytes_->data() + offset_, take);
      offset_ += take;
    }
    return take;
  }

 private:
  std::shared_ptr<const std::string> bytes_;
  std::string name_;
  std::size_t offset_ = 0;
};

std::string joinRoot(const std::string& root, const std::string& relative) {
  if (root.empty()) return relative;
  if (root.back() == '/') return root + relative;
  return root + "/" + relative;
}

// Size first, then hash: a truncated file is the common case after an interrupted
// write, and reporting "sha256 mismatch" for it sends whoever reads the log
// looking for a wrong version instead of a short file.
void checkSize(const AssetFile& file, std::uint64_t actual) {
  if (actual != file.bytes) {
    throw TextException(TextErrorCode::AssetIntegrityMismatch,
                        "size mismatch for \"" + file.path + "\": expected " + std::to_string(file.bytes) +
                            " bytes, got " + std::to_string(actual));
  }
}

void checkDigest(const AssetFile& file, const std::string& actual) {
  if (actual != file.sha256) {
    throw TextException(TextErrorCode::AssetIntegrityMismatch,
                        "sha256 mismatch for \"" + file.path + "\": expected " + file.sha256 + ", got " + actual);
  }
}

}  // namespace

const char* assetStorageName(AssetStorage storage) {
  switch (storage) {
    case AssetStorage::FilePath:
      return "FilePath";
    case AssetStorage::Memory:
      return "Memory";
    case AssetStorage::ExtractedFile:
      return "ExtractedFile";
  }
  return "Unknown";
}

std::string AssetStream::readAll() {
  std::string out;
  std::vector<char> buffer(64 * 1024);
  while (true) {
    const std::size_t read = this->read(buffer.data(), buffer.size());
    if (read == 0) break;
    out.append(buffer.data(), read);
  }
  return out;
}

const std::string& AssetHandle::filePath() const {
  if (storage_ == AssetStorage::Memory) {
    throw TextException(TextErrorCode::InvalidInput,
                        "asset \"" + file_.path + "\" is Memory-backed and has no file path");
  }
  return filePath_;
}

std::unique_ptr<AssetStream> AssetHandle::open() const {
  if (storage_ == AssetStorage::Memory) {
    // The stream keeps its own shared_ptr to the bytes, so it survives the handle.
    return std::make_unique<MemoryAssetStream>(bytes_, file_.path);
  }
  return std::make_unique<FileAssetStream>(filePath_);
}

std::string AssetHandle::describe() const {
  std::string out = "storage=";
  out += assetStorageName(storage_);
  if (storage_ != AssetStorage::Memory) {
    out += " path=";
    out += filePath_;
  }
  out += " unitPath=";
  out += file_.path;
  return out;
}

AssetHandle AssetHandle::fromMemory(AssetFile file, std::shared_ptr<const std::string> bytes) {
  AssetHandle handle;
  handle.storage_ = AssetStorage::Memory;
  handle.file_ = std::move(file);
  handle.bytes_ = std::move(bytes);
  return handle;
}

RootedFileAssetResolver::RootedFileAssetResolver(AssetManifest manifest, std::string root, bool verify)
    : manifest_(std::move(manifest)), root_(std::move(root)), verify_(verify) {
  if (root_.empty()) {
    throw TextException(TextErrorCode::ConfigInvalid, "RootedFileAssetResolver needs a non-empty root");
  }
}

AssetHandle RootedFileAssetResolver::resolve(const std::string& logicalPath) {
  const AssetFile* file = manifest_.file(logicalPath);
  if (file == nullptr) {
    // "Not in the manifest" is a packaging decision (or a typo in the caller),
    // and it is permanent: retrying resolves nothing.
    throw TextException(TextErrorCode::AssetNotFound, "\"" + logicalPath + "\" is not in the asset manifest");
  }

  const std::string absolute = joinRoot(root_, file->path);
  if (verify_) {
    bool alreadyVerified = false;
    {
      const std::lock_guard<std::mutex> lock(mutex_);
      alreadyVerified = verified_.count(absolute) != 0;
    }
    if (!alreadyVerified) {
      verifyOrThrow(*file, absolute);
      const std::lock_guard<std::mutex> lock(mutex_);
      verified_.insert(absolute);
    }
  }

  AssetHandle handle;
  handle.storage_ = AssetStorage::FilePath;
  handle.file_ = *file;
  handle.filePath_ = absolute;
  return handle;
}

void RootedFileAssetResolver::invalidate() {
  const std::lock_guard<std::mutex> lock(mutex_);
  verified_.clear();
}

void RootedFileAssetResolver::verifyOrThrow(const AssetFile& file, const std::string& absolutePath) {
  std::ifstream stream(absolutePath, std::ios::binary);
  if (!stream) {
    throw TextException(TextErrorCode::AssetNotFound, "missing file for \"" + file.path + "\" at " + absolutePath);
  }

  // Streamed, not slurped: a 5MB dictionary reads fine either way, but the same
  // code path will hash model weights later, and holding a whole asset in memory
  // to compute a digest is a peak-memory cost with no upside.
  std::array<char, 64 * 1024> buffer{};
  Sha256 hasher;
  std::uint64_t total = 0;
  while (true) {
    stream.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
    const auto read = static_cast<std::size_t>(stream.gcount());
    if (read != 0) {
      total += static_cast<std::uint64_t>(read);
      // Stop early on a file that is already too large: hashing the rest only
      // spends time to reach the same verdict.
      if (total > file.bytes) checkSize(file, total);
      hasher.update(std::string_view(buffer.data(), read));
    }
    if (read < buffer.size()) break;
  }
  if (stream.bad()) {
    throw TextException(TextErrorCode::AssetNotFound, "read failed for \"" + file.path + "\" at " + absolutePath);
  }

  checkSize(file, total);
  checkDigest(file, hasher.hexDigest());
}

}  // namespace nitro::onnx::text::assets