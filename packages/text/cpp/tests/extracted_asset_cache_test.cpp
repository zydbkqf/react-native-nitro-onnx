// Extraction behaviour, on a desktop: the platform layer only supplies bytes, so
// every rule that can actually be wrong - reuse, re-extraction, temp files,
// concurrent first visit, purging - is exercised here rather than on a device
// where a failure is a flaky bug report.
//
// Android contributes an AAssetManager-backed AssetSource and nothing else, so
// the only untested part is the twelve lines that call AAsset_read.

#include <atomic>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "TextErrors.hpp"
#include "assets/asset_source.hpp"
#include "assets/extracted_asset_cache.hpp"
#include "base/sha256.hpp"

using nitro::onnx::text::sha256Hex;
using nitro::onnx::text::TextErrorCode;
using nitro::onnx::text::TextException;
using nitro::onnx::text::assets::AssetFile;
using nitro::onnx::text::assets::AssetHandle;
using nitro::onnx::text::assets::AssetManifest;
using nitro::onnx::text::assets::AssetSource;
using nitro::onnx::text::assets::AssetStorage;
using nitro::onnx::text::assets::AssetStream;
using nitro::onnx::text::assets::AssetUnit;
using nitro::onnx::text::assets::ExtractedAssetCache;
using nitro::onnx::text::assets::FileAssetSource;

namespace {

namespace fs = std::filesystem;

int failures = 0;
const std::string kDigest(64, 'a');
const std::string kJieba = "dict/jieba/jieba.dict.utf8";
const std::string kHmm = "dict/jieba/hmm_model.utf8";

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
    const std::string message(error.what());
    if (message.find(fragment) == std::string::npos) {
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

// Counts how many times the cache actually asks the platform for bytes. Reuse is
// only real if this stays at one across resolves - a path that exists is not
// proof that nothing was re-copied.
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

AssetFile fileEntry(const std::string& path, const std::string& content) {
  return AssetFile{path, sha256Hex(content), static_cast<std::uint64_t>(content.size())};
}

AssetUnit unitWith(std::string id, std::vector<AssetFile> files) {
  AssetUnit unit;
  unit.unit = std::move(id);
  unit.component = "tokenizer";
  unit.languages = {"zh"};
  unit.files = std::move(files);
  return unit;
}

// "Nothing was published" cannot be asked through unitDirectory(), which would
// itself throw; look for the bytes instead.
bool anyFileNamed(const fs::path& root, const std::string& name) {
  if (!fs::exists(root)) return false;
  for (const auto& entry : fs::recursive_directory_iterator(root)) {
    if (entry.is_regular_file() && entry.path().filename() == name) return true;
  }
  return false;
}

bool hasTemporaryFile(const fs::path& root) {
  for (const auto& entry : fs::recursive_directory_iterator(root)) {
    if (entry.path().filename().string().rfind(".tmp-", 0) == 0) return true;
  }
  return false;
}

}  // namespace

int main() {
  // Not the executable's own name: the same path would be deleted and recreated as
  // a directory, and the next build would fail with "is a directory".
  const fs::path base = fs::path(NITRO_ONNX_TEXT_TEST_TMP) / "extracted_cache_work";
  fs::remove_all(base);

  const fs::path sourceRoot = base / "source";
  const fs::path cacheRoot = base / "cache";
  const std::string content = "jieba dictionary placeholder\n";
  writeFile(sourceRoot / kJieba, content);

  const AssetManifest manifest =
      AssetManifest::fromUnits({unitWith("dict-jieba", {fileEntry(kJieba, content)})}, kDigest);

  // Cold extraction, then reuse without touching the source again.
  {
    auto source = std::make_shared<CountingSource>(sourceRoot.string());
    ExtractedAssetCache cache(manifest, cacheRoot.string(), source);

    AssetHandle handle = cache.resolve(kJieba);
    check(handle.storage() == AssetStorage::ExtractedFile, "extracted asset reports ExtractedFile");
    check(fs::is_regular_file(handle.filePath()), "extracted file exists");
    check(readFile(handle.filePath()) == content, "extracted bytes match the source");
    check(handle.file().sha256 == sha256Hex(content), "handle carries the manifest identity");
    check(handle.open()->readAll() == content, "stream reads the extracted bytes");
    check(source->opens == 1, "first resolve opens the source once");
    check(!hasTemporaryFile(cacheRoot), "no temp file survives a successful extraction");

    const auto stamp = fs::last_write_time(handle.filePath());
    AssetHandle again = cache.resolve(kJieba);
    check(again.filePath() == handle.filePath(), "second resolve returns the same path");
    check(source->opens == 1, "second resolve does not re-open the source");
    check(fs::last_write_time(again.filePath()) == stamp, "second resolve does not rewrite the file");
  }

  // Second cold start: the file is already there, so a fresh process (a new cache
  // object) must not copy it again. This is the assertion behind "extracted once,
  // reused for the life of the install".
  {
    auto source = std::make_shared<CountingSource>(sourceRoot.string());
    ExtractedAssetCache cache(manifest, cacheRoot.string(), source);
    AssetHandle handle = cache.resolve(kJieba);
    check(source->opens == 0, "cold start over an existing extraction does not open the source");
    check(readFile(handle.filePath()) == content, "and the existing bytes are good");
  }

  // A same-size, different-content file is what a half-applied update looks like:
  // only the digest catches it.
  {
    auto source = std::make_shared<CountingSource>(sourceRoot.string());
    ExtractedAssetCache cache(manifest, cacheRoot.string(), source);
    const std::string target = cache.resolve(kJieba).filePath();
    writeFile(target, std::string(content.size(), 'z'));

    ExtractedAssetCache fresh(manifest, cacheRoot.string(), source);
    AssetHandle handle = fresh.resolve(kJieba);
    check(readFile(handle.filePath()) == content, "same-size corruption is re-extracted");
    // The file on disk was already good, so the source is opened exactly once: for
    // the re-extraction. Reuse never touches the platform.
    check(source->opens == 1, "corruption costs one source open");
  }

  // The blocks above all build a *fresh* cache object, which is why they never
  // exercised the in-process "already verified" shortcut. These two do: the same
  // object must notice that its own extracted file left the directory it wrote to.
  // A second resolve() that returned the remembered path here would hand a caller
  // a path to nothing.
  {
    // Its own cache root: the shared one above already holds a good extraction, so
    // "first resolve extracts once" would be a statement about the wrong thing.
    const fs::path ownRoot = base / "cache-inprocess";
    auto source = std::make_shared<CountingSource>(sourceRoot.string());
    ExtractedAssetCache cache(manifest, ownRoot.string(), source);
    const std::string target = cache.resolve(kJieba).filePath();
    check(source->opens == 1, "first resolve extracts once");

    fs::remove(target);
    AssetHandle handle = cache.resolve(kJieba);
    check(fs::is_regular_file(handle.filePath()), "deleting the extracted file makes resolve re-extract");
    check(readFile(handle.filePath()) == content, "re-extracted bytes are complete");
    check(source->opens == 2, "the re-extraction opened the source again");

    // Same size, different bytes, same process: only a stat that notices the
    // change can catch this, since the digest is not recomputed per call.
    writeFile(target, std::string(content.size(), 'z'));
    check(readFile(cache.resolve(kJieba).filePath()) == content, "in-process same-size corruption is re-extracted");
  }

  // Truncation is the common interrupted-write shape.
  {
    auto source = std::make_shared<CountingSource>(sourceRoot.string());
    ExtractedAssetCache cache(manifest, cacheRoot.string(), source);
    const std::string target = cache.resolve(kJieba).filePath();
    {
      std::ofstream stream(target, std::ios::binary | std::ios::trunc);
      stream << "half";
    }

    ExtractedAssetCache fresh(manifest, cacheRoot.string(), source);
    check(readFile(fresh.resolve(kJieba).filePath()) == content, "truncated extraction is redone");
  }

  // verify=false trades that check for speed; this records what it gives up so
  // nobody "optimises" the default without seeing the cost.
  {
    auto source = std::make_shared<CountingSource>(sourceRoot.string());
    ExtractedAssetCache cache(manifest, cacheRoot.string(), source);
    const std::string target = cache.resolve(kJieba).filePath();
    writeFile(target, std::string(content.size(), 'z'));

    ExtractedAssetCache lenient(manifest, cacheRoot.string(), source, /*verify=*/false);
    check(readFile(lenient.resolve(kJieba).filePath()) == std::string(content.size(), 'z'),
          "verify=false accepts a same-size file and hands out the corrupted bytes");
    // Restore for the tests that follow.
    writeFile(target, content);
  }

  // A path the manifest never declared, and an asset the platform does not have.
  {
    auto source = std::make_shared<CountingSource>(sourceRoot.string());
    ExtractedAssetCache cache(manifest, cacheRoot.string(), source);
    checkCode([&] { cache.resolve("dict/jieba/absent.utf8"); }, TextErrorCode::AssetNotFound, "not in the asset manifest",
              "unknown path");

    const fs::path emptySource = base / "source-empty";
    fs::create_directories(emptySource);
    auto missing = std::make_shared<CountingSource>(emptySource.string());
    ExtractedAssetCache other(manifest, (base / "cache-missing").string(), missing);
    checkCode([&] { other.resolve(kJieba); }, TextErrorCode::AssetNotFound, "asset source has no file",
              "missing source asset");
    check(!anyFileNamed(base / "cache-missing", "jieba.dict.utf8"), "nothing extracted for a missing source");
  }

  // The manifest is the authority on identity: a source that disagrees with it is
  // rejected instead of being written out.
  {
    auto source = std::make_shared<CountingSource>(sourceRoot.string());
    const AssetManifest wrongDigest = AssetManifest::fromUnits(
        {unitWith("dict-jieba", {AssetFile{kJieba, std::string(64, 'b'), content.size()}})}, kDigest);
    const fs::path root = base / "cache-digest";
    ExtractedAssetCache cache(wrongDigest, root.string(), source);
    checkCode([&] { cache.resolve(kJieba); }, TextErrorCode::AssetIntegrityMismatch, "sha256 mismatch",
              "source digest disagrees with the manifest");
    check(!anyFileNamed(root, "jieba.dict.utf8"), "mismatched bytes are not published");
    check(!fs::exists(root) || !hasTemporaryFile(root), "mismatch leaves no temp file");

    const AssetManifest wrongSize = AssetManifest::fromUnits(
        {unitWith("dict-jieba", {AssetFile{kJieba, sha256Hex(content), content.size() + 10}})}, kDigest);
    ExtractedAssetCache sized(wrongSize, (base / "cache-size").string(), source);
    checkCode([&] { sized.resolve(kJieba); }, TextErrorCode::AssetIntegrityMismatch, "manifest says",
              "source shorter than the manifest claims");
  }

  // A cache directory that cannot be created: the code has to say "retry", not
  // hand back a path that will fail later inside cppjieba.
  {
    const fs::path blocker = base / "blocked";
    writeFile(blocker, "not a directory\n");
    auto source = std::make_shared<CountingSource>(sourceRoot.string());
    ExtractedAssetCache cache(manifest, blocker.string(), source);
    checkCode([&] { cache.resolve(kJieba); }, TextErrorCode::AssetExtractFailed, "failed-retryable",
              "unwritable cache directory");
  }

  // Two threads meeting a cold cache: exactly one extraction, and nobody gets a
  // path to a partial file.
  {
    auto source = std::make_shared<CountingSource>(sourceRoot.string());
    ExtractedAssetCache cache(manifest, (base / "cache-threads").string(), source);
    std::vector<std::string> paths(4);
    std::vector<std::thread> threads;
    for (int index = 0; index < 4; ++index) {
      threads.emplace_back([&cache, &paths, index] {
        paths[static_cast<std::size_t>(index)] = cache.resolve(kJieba).filePath();
      });
    }
    for (std::thread& thread : threads) thread.join();

    check(source->opens == 1, "concurrent first visit extracts once");
    for (const std::string& path : paths) check(path == paths.front(), "every thread sees the same path");
    check(readFile(paths.front()) == content, "concurrent extraction leaves complete bytes");
    check(!hasTemporaryFile(base / "cache-threads"), "concurrent extraction leaves no temp file");
  }

  // A unit with several files, for the consumers that take a directory (cppjieba).
  {
    const std::string hmm = "hmm model placeholder\n";
    writeFile(sourceRoot / kHmm, hmm);
    const AssetManifest multi =
        AssetManifest::fromUnits({unitWith("dict-jieba", {fileEntry(kJieba, content), fileEntry(kHmm, hmm)})}, kDigest);
    auto source = std::make_shared<CountingSource>(sourceRoot.string());
    ExtractedAssetCache cache(multi, (base / "cache-unit").string(), source);

    const std::string directory = cache.unitDirectory("dict-jieba");
    check(fs::is_regular_file(fs::path(directory) / kJieba), "unit directory mirrors the first manifest path");
    check(fs::is_regular_file(fs::path(directory) / kHmm), "unit directory mirrors the second manifest path");
    check(readFile(fs::path(directory) / kHmm) == hmm, "unit directory bytes are complete");
    checkCode([&] { cache.unitDirectory("dict-absent"); }, TextErrorCode::AssetNotFound, "not in the asset manifest",
              "unknown unit");
  }

  // Purging: directories this manifest no longer names go, once they are old
  // enough that another process cannot still be writing them.
  {
    const fs::path root = base / "cache-purge";
    auto source = std::make_shared<CountingSource>(sourceRoot.string());
    ExtractedAssetCache cache(manifest, root.string(), source);
    const std::string current = cache.unitDirectory("dict-jieba");

    const fs::path stale = root / "dict-spell-en-0123456789abcdef";
    writeFile(stale / "dict/en.dic", "stale\n");
    const fs::path fresh = root / "dict-zh-aux-fedcba9876543210";
    writeFile(fresh / "aux.txt", "young\n");

    // A temp file left by a crash, inside a directory that is still current.
    const fs::path leftover = fs::path(current) / ".tmp-999-1-leftover";
    writeFile(leftover, "partial");

    const auto old = fs::file_time_type::clock::now() - std::chrono::hours(2);
    fs::last_write_time(stale, old);
    fs::last_write_time(leftover, old);

    // A threshold of zero would make everything eligible, including the directory
    // written a moment ago; the test uses a real one on purpose.
    check(cache.purgeObsolete(std::chrono::minutes(1)) == 1, "purge removes exactly the obsolete directory");
    check(!fs::exists(stale), "obsolete directory is gone");
    check(fs::exists(fresh), "young directory from another manifest is kept");
    check(fs::exists(current), "current unit directory is kept");
    check(!fs::exists(leftover), "stale temp file inside a current directory is removed");

    // With a real threshold nothing qualifies, which is what makes the age check
    // usable when two processes share the cache.
    const fs::path stale2 = root / "dict-old-aaaabbbbccccdddd";
    writeFile(stale2 / "x", "x\n");
    check(cache.purgeObsolete(std::chrono::hours(1)) == 0, "freshly written obsolete directory is not purged");
    check(fs::exists(stale2), "and it is still there");
  }

  if (failures != 0) {
    std::fprintf(stderr, "extracted_asset_cache_test: %d failure(s)\n", failures);
    return 1;
  }
  std::fprintf(stdout, "extracted_asset_cache_test: ok\n");
  return 0;
}