#include "assets/asset_source.hpp"

#include <filesystem>
#include <fstream>
#include <utility>

#include "TextErrors.hpp"

namespace nitro::onnx::text::assets {

namespace {

class SourceFileStream final : public AssetStream {
 public:
  explicit SourceFileStream(std::string path) : path_(std::move(path)), stream_(path_, std::ios::binary) {
    if (!stream_) {
      throw TextException(TextErrorCode::AssetNotFound, "asset source has no file at " + path_);
    }
  }

  std::size_t read(void* destination, std::size_t size) override {
    stream_.read(static_cast<char*>(destination), static_cast<std::streamsize>(size));
    const auto read = static_cast<std::size_t>(stream_.gcount());
    if (read == 0 && stream_.bad()) {
      throw TextException(TextErrorCode::AssetNotFound, "read failed on " + path_);
    }
    return read;
  }

 private:
  std::string path_;
  std::ifstream stream_;
};

}  // namespace

std::string joinAssetRoot(const std::string& root, const std::string& relative) {
  if (root.empty()) return relative;
  if (root.back() == '/') return root + relative;
  return root + "/" + relative;
}

FileAssetSource::FileAssetSource(std::string root) : root_(std::move(root)) {
  if (root_.empty()) {
    throw TextException(TextErrorCode::ConfigInvalid, "FileAssetSource needs a non-empty root");
  }
}

std::unique_ptr<AssetStream> FileAssetSource::open(const std::string& logicalPath) const {
  return std::make_unique<SourceFileStream>(joinAssetRoot(root_, logicalPath));
}

std::uint64_t FileAssetSource::size(const std::string& logicalPath) const {
  const std::string path = joinAssetRoot(root_, logicalPath);
  std::error_code ec;
  const auto bytes = std::filesystem::file_size(path, ec);
  if (ec) throw TextException(TextErrorCode::AssetNotFound, "asset source has no file at " + path);
  return static_cast<std::uint64_t>(bytes);
}

}  // namespace nitro::onnx::text::assets