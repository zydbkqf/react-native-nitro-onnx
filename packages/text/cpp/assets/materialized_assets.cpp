#include "assets/materialized_assets.hpp"

#include <filesystem>
#include <utility>
#include <vector>

#include "TextErrors.hpp"
#include "assets/asset_file_ops.hpp"
#include "base/sha256.hpp"

namespace nitro::onnx::text::assets {

namespace fs = std::filesystem;

namespace {

// The directory is named after the logical path, not its basename: two callers can
// legitimately pass "dict/en.dic" and "dict_en.dic", and a scheme that flattens
// separators would hand them the same file.
std::string directoryName(const std::string& logicalPath) {
  return "unlisted-" + sha256Hex(logicalPath).substr(0, 16);
}

bool olderThan(const fs::path& path, std::chrono::seconds minAge) {
  std::error_code ec;
  const auto stamp = fs::last_write_time(path, ec);
  if (ec) return false;
  const auto age = fs::file_time_type::clock::now() - stamp;
  return age >= std::chrono::duration_cast<fs::file_time_type::duration>(minAge);
}

}  // namespace

MaterializedAssets::MaterializedAssets(std::string root, std::shared_ptr<const AssetSource> source)
    : root_(std::move(root)), source_(std::move(source)) {
  if (root_.empty()) {
    throw TextException(TextErrorCode::ConfigInvalid, "MaterializedAssets needs a non-empty root");
  }
  if (source_ == nullptr) {
    throw TextException(TextErrorCode::ConfigInvalid, "MaterializedAssets needs an asset source");
  }
}

std::string MaterializedAssets::directoryFor(const std::string& logicalPath) const {
  return joinAssetRoot(root_, directoryName(logicalPath));
}

std::shared_ptr<std::mutex> MaterializedAssets::lockFor(const std::string& logicalPath) {
  const std::lock_guard<std::mutex> lock(mutex_);
  auto& slot = locks_[logicalPath];
  if (slot == nullptr) slot = std::make_shared<std::mutex>();
  return slot;
}

std::string MaterializedAssets::pathFor(const std::string& logicalPath) {
  const std::shared_ptr<std::mutex> lock = lockFor(logicalPath);
  const std::lock_guard<std::mutex> guard(*lock);

  const std::string basename = fs::path(logicalPath).filename().string();
  if (basename.empty()) {
    throw TextException(TextErrorCode::AssetNotFound, "\"" + logicalPath + "\" has no file name");
  }
  const std::string directory = directoryFor(logicalPath);
  const std::string target = joinAssetRoot(directory, basename);

  // Size only, and only to *reject*: with no expected digest, accepting on size is
  // the strongest cheap statement available. See the class comment for what that
  // costs on an app update.
  const std::uint64_t sourceBytes = source_->size(logicalPath);
  std::error_code ec;
  if (fs::is_regular_file(target, ec) && !ec && fs::file_size(target, ec) == sourceBytes && !ec) return target;

  fs::create_directories(directory, ec);
  if (ec) detail::failExtraction("cannot create " + directory + ": " + ec.message());

  std::unique_ptr<AssetStream> input = source_->open(logicalPath);
  detail::writeAtomically(*input, target, nullptr);
  return target;
}

// Startup-only by contract (see the header): a directory that is merely old is
// indistinguishable from one whose path is still held by a caller.
std::size_t MaterializedAssets::purge(std::chrono::seconds minAge) {
  std::error_code ec;
  if (!fs::is_directory(root_, ec)) return 0;

  std::size_t removed = 0;
  std::vector<fs::directory_entry> entries;
  for (const auto& entry : fs::directory_iterator(root_, ec)) entries.push_back(entry);

  for (const fs::directory_entry& entry : entries) {
    if (!entry.is_directory(ec)) continue;
    if (!olderThan(entry.path(), minAge)) continue;
    std::error_code removeEc;
    fs::remove_all(entry.path(), removeEc);
    if (!removeEc) ++removed;
  }
  return removed;
}

}  // namespace nitro::onnx::text::assets