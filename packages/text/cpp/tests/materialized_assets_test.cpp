// The compat path: a caller passes `bundle:` / `asset:` for its own dictionary, and
// the platform has to hand back a real file. No manifest describes those bytes, so
// the reuse rule here is weaker by necessity - the test records exactly how much,
// so the weakness stays a documented trade instead of an accident.

#include <atomic>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "TextErrors.hpp"
#include "assets/asset_source.hpp"
#include "assets/materialized_assets.hpp"

using nitro::onnx::text::TextErrorCode;
using nitro::onnx::text::TextException;
using nitro::onnx::text::assets::AssetSource;
using nitro::onnx::text::assets::AssetStream;
using nitro::onnx::text::assets::FileAssetSource;
using nitro::onnx::text::assets::MaterializedAssets;

namespace {

namespace fs = std::filesystem;

int failures = 0;

void check(bool condition, const std::string& what) {
  if (!condition) {
    std::fprintf(stderr, "FAIL %s\n", what.c_str());
    ++failures;
  }
}

template <typename Function>
void checkCode(Function&& function, TextErrorCode code, const std::string& fragment, const std::string& what) {
  try {
    function();
  } catch (const TextException& error) {
    if (error.code() != code) {
      std::fprintf(stderr, "FAIL %s: wrong code %s\n", what.c_str(), error.what());
      ++failures;
      return;
    }
    if (std::string(error.what()).find(fragment) == std::string::npos) {
      std::fprintf(stderr, "FAIL %s: message \"%s\" lacks \"%s\"\n", what.c_str(), error.what(), fragment.c_str());
      ++failures;
    }
    return;
  }
  std::fprintf(stderr, "FAIL %s: accepted\n", what.c_str());
  ++failures;
}

void writeFile(const fs::path& path, const std::string& bytes) {
  fs::create_directories(path.parent_path());
  std::ofstream stream(path, std::ios::binary | std::ios::trunc);
  stream.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

std::string readFile(const fs::path& path) {
  std::ifstream stream(path, std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(stream)), std::istreambuf_iterator<char>());
}

class CountingSource final : public AssetSource {
 public:
  explicit CountingSource(std::string root) : inner_(std::move(root)) {}

  std::unique_ptr<AssetStream> open(const std::string& logicalPath) const override {
    ++opens;
    return inner_.open(logicalPath);
  }
  std::uint64_t size(const std::string& logicalPath) const override { return inner_.size(logicalPath); }

  mutable std::atomic<int> opens{0};

 private:
  FileAssetSource inner_;
};

bool hasTemporaryFile(const fs::path& root) {
  if (!fs::exists(root)) return false;
  for (const auto& entry : fs::recursive_directory_iterator(root)) {
    if (entry.path().filename().string().rfind(".tmp-", 0) == 0) return true;
  }
  return false;
}

}  // namespace

int main() {
  const fs::path base = fs::path(NITRO_ONNX_TEXT_TEST_TMP) / "materialized_assets_work";
  fs::remove_all(base);

  const fs::path sourceRoot = base / "source";
  const std::string dictionary = "hunspell dictionary placeholder\n";
  writeFile(sourceRoot / "spell/en_US.dic", dictionary);

  // First use extracts, second use reuses without touching the source.
  {
    auto source = std::make_shared<CountingSource>(sourceRoot.string());
    const fs::path root = base / "cache";
    MaterializedAssets assets(root.string(), source);

    const std::string path = assets.pathFor("spell/en_US.dic");
    check(fs::is_regular_file(path), "materialized file exists");
    check(readFile(path) == dictionary, "materialized bytes match the source");
    check(source->opens == 1, "first use copies once");
    check(!hasTemporaryFile(root), "no temp file survives");

    const auto stamp = fs::last_write_time(path);
    check(assets.pathFor("spell/en_US.dic") == path, "second use returns the same path");
    check(source->opens == 1, "second use does not copy again");
    check(fs::last_write_time(path) == stamp, "second use does not rewrite the file");
  }

  // A new process (a new object over the same root) also reuses.
  {
    auto source = std::make_shared<CountingSource>(sourceRoot.string());
    MaterializedAssets assets((base / "cache").string(), source);
    check(readFile(assets.pathFor("spell/en_US.dic")) == dictionary, "cold restart reuses the extraction");
    check(source->opens == 0, "cold restart does not open the source");
  }

  // Paths that flatten to the same name under the old scheme must not share a file:
  // this is the bug the old `nni-text-<size>-<name>` naming had ("/" became "_").
  {
    writeFile(sourceRoot / "spell_en_US.dic", "the other dictionary\n");
    auto source = std::make_shared<CountingSource>(sourceRoot.string());
    MaterializedAssets assets((base / "cache-collide").string(), source);

    const std::string first = assets.pathFor("spell/en_US.dic");
    const std::string second = assets.pathFor("spell_en_US.dic");
    check(first != second, "two paths that differ only in a separator get different files");
    check(readFile(first) != readFile(second), "and each keeps its own bytes");
  }

  // An update that changes the size is picked up; one that keeps the size is not.
  // The second half is the documented cost of having no expected digest.
  {
    const fs::path mutableSource = base / "source-update";
    writeFile(mutableSource / "spell/en_US.dic", "short\n");
    auto source = std::make_shared<CountingSource>(mutableSource.string());
    MaterializedAssets assets((base / "cache-update").string(), source);
    const std::string path = assets.pathFor("spell/en_US.dic");
    check(readFile(path) == "short\n", "first version is extracted");

    writeFile(mutableSource / "spell/en_US.dic", "a much longer dictionary\n");
    check(readFile(assets.pathFor("spell/en_US.dic")) == "a much longer dictionary\n",
          "a size change is re-extracted");

    writeFile(mutableSource / "spell/en_US.dic", "A MUCH LONGER DICTIONARY\n");
    check(readFile(assets.pathFor("spell/en_US.dic")) == "a much longer dictionary\n",
          "a same-size change is NOT noticed - manifest paths exist for this");
  }

  // Missing asset, and a path with no file name.
  {
    auto source = std::make_shared<CountingSource>(sourceRoot.string());
    MaterializedAssets assets((base / "cache-missing").string(), source);
    checkCode([&] { assets.pathFor("spell/absent.dic"); }, TextErrorCode::AssetNotFound, "asset source has no file",
              "missing asset");
    check(!hasTemporaryFile(base / "cache-missing"), "missing asset leaves no temp file");
  }

  // Unwritable root: the caller gets a retryable extract failure, not a path.
  {
    const fs::path blocker = base / "blocked";
    writeFile(blocker, "not a directory\n");
    auto source = std::make_shared<CountingSource>(sourceRoot.string());
    MaterializedAssets assets(blocker.string(), source);
    checkCode([&] { assets.pathFor("spell/en_US.dic"); }, TextErrorCode::AssetExtractFailed, "failed-retryable",
              "unwritable root");
  }

  // Purging is by age, and only on request.
  {
    auto source = std::make_shared<CountingSource>(sourceRoot.string());
    const fs::path root = base / "cache-purge";
    MaterializedAssets assets(root.string(), source);
    const std::string path = assets.pathFor("spell/en_US.dic");
    const fs::path old = root / "unlisted-0000000000000000";
    writeFile(old / "x.dic", "old\n");
    const auto stamp = fs::file_time_type::clock::now() - std::chrono::hours(48);
    fs::last_write_time(old, stamp);

    check(assets.purge(std::chrono::hours(24)) == 1, "purge removes exactly the aged directory");
    check(!fs::exists(old), "aged directory is gone");
    check(fs::exists(path), "the extraction in use is kept");
    check(assets.purge(std::chrono::hours(24)) == 0, "and a second purge finds nothing");
  }

  if (failures != 0) {
    std::fprintf(stderr, "materialized_assets_test: %d failure(s)\n", failures);
    return 1;
  }
  std::fprintf(stdout, "materialized_assets_test: ok\n");
  return 0;
}