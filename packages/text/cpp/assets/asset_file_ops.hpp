#pragma once

#include <fcntl.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>

#include "TextErrors.hpp"
#include "assets/asset_manifest.hpp"
#include "assets/asset_resolver.hpp"
#include "base/sha256.hpp"

namespace nitro::onnx::text::assets::detail {

// Internal to the asset layer: the mechanics of publishing a file, shared by the
// manifest cache and the unmanaged extractor. Both need exactly the same rules -
// temp file in the target directory, fsync, rename, no half-written file on any
// error path - and a second copy of them is a second place to get the order wrong.

constexpr std::size_t kCopyChunk = 64 * 1024;

inline std::atomic<unsigned long>& tempCounter() {
  static std::atomic<unsigned long> counter{0};
  return counter;
}

[[noreturn]] inline void failExtraction(const std::string& detail) {
  // The prefix is part of the contract, not decoration: a full cache directory or
  // a vanished source is worth retrying, and the JS layer decides that by string
  // match on the recoverable kind of failure.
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

// Unlinks the temporary file unless the write committed. A destructor is what
// makes "no half-written file on disk" true on every error path, including an
// exception thrown by the source stream.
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

inline void writeAll(int fd, const char* data, std::size_t size, const std::string& path) {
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

struct CopyResult {
  std::uint64_t bytes = 0;
  std::string sha256;
};

// Copies `input` to `target` atomically and returns what was written.
//
// `expected` is the manifest's idea of the file, or nullptr when nothing describes
// it (a user-supplied dictionary). With an expectation, the bytes are checked
// while they are being copied - the hash is free there, and skipping it would turn
// "packaged asset and manifest disagree" into a silent success.
inline CopyResult writeAtomically(AssetStream& input, const std::string& target, const AssetFile* expected) {
  const std::size_t slash = target.rfind('/');
  const std::string directory = slash == std::string::npos ? std::string() : target.substr(0, slash);
  const std::string basename = slash == std::string::npos ? target : target.substr(slash + 1);

  const std::string temp = (directory.empty() ? std::string() : directory + "/") + ".tmp-" +
                           std::to_string(::getpid()) + "-" + std::to_string(tempCounter().fetch_add(1) + 1) + "-" +
                           basename;
  TemporaryFile temporary(temp);

  FileDescriptor fd(::open(temp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644));
  if (fd.get() < 0) failExtraction("cannot create " + temp + ": " + std::strerror(errno));

  std::array<char, kCopyChunk> buffer{};
  Sha256 hasher;
  CopyResult result;
  while (true) {
    const std::size_t read = input.read(buffer.data(), buffer.size());
    if (read == 0) break;
    result.bytes += static_cast<std::uint64_t>(read);
    if (expected != nullptr && result.bytes > expected->bytes) {
      // Stop early: hashing the rest only spends time to reach the same verdict.
      throw TextException(TextErrorCode::AssetIntegrityMismatch,
                          "source for \"" + expected->path + "\" is longer than the manifest's " +
                              std::to_string(expected->bytes) + " bytes");
    }
    hasher.update(std::string_view(buffer.data(), read));
    writeAll(fd.get(), buffer.data(), read, temp);
  }

  // fsync before rename: rename makes the *name* atomic, not the contents. Without
  // this a power cut can leave a complete-looking name over unwritten blocks.
  if (::fsync(fd.get()) != 0) failExtraction("cannot flush " + temp + ": " + std::strerror(errno));
  fd.close();

  result.sha256 = hasher.hexDigest();
  if (expected != nullptr) {
    if (result.bytes != expected->bytes) {
      throw TextException(TextErrorCode::AssetIntegrityMismatch,
                          "source for \"" + expected->path + "\" is " + std::to_string(result.bytes) +
                              " bytes, manifest says " + std::to_string(expected->bytes));
    }
    if (result.sha256 != expected->sha256) {
      throw TextException(TextErrorCode::AssetIntegrityMismatch,
                          "sha256 mismatch for \"" + expected->path + "\": expected " + expected->sha256 + ", got " +
                              result.sha256);
    }
  }

  if (::rename(temp.c_str(), target.c_str()) != 0) {
    failExtraction("cannot rename " + temp + " to " + target + ": " + std::strerror(errno));
  }
  temporary.commit();
  return result;
}

}  // namespace nitro::onnx::text::assets::detail