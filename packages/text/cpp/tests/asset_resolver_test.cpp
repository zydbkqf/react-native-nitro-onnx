// Resolver behaviour that has a failure mode: what happens when the file is
// missing, truncated, silently replaced, or asked for through a path the
// manifest never declared. The happy path is one test; the rest are the states
// that turn into "works on my machine" bugs on the platforms that extract.

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include "TextErrors.hpp"
#include "assets/asset_resolver.hpp"
#include "base/sha256.hpp"

using nitro::onnx::text::TextErrorCode;
using nitro::onnx::text::TextException;
using nitro::onnx::text::sha256Hex;
using nitro::onnx::text::assets::AssetFile;
using nitro::onnx::text::assets::AssetHandle;
using nitro::onnx::text::assets::AssetManifest;
using nitro::onnx::text::assets::AssetStorage;
using nitro::onnx::text::assets::AssetUnit;
using nitro::onnx::text::assets::RootedFileAssetResolver;

namespace {

int failures = 0;
const std::string kDigest(64, 'a');
const std::string kLogical = "dict/jieba/tiny.utf8";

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

void writeFile(const std::filesystem::path& path, const std::string& bytes) {
  std::filesystem::create_directories(path.parent_path());
  std::ofstream stream(path, std::ios::binary | std::ios::trunc);
  stream.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

AssetManifest manifestFor(const std::string& content) {
  AssetUnit unit;
  unit.unit = "dict-jieba";
  unit.component = "tokenizer";
  unit.languages = {"zh"};
  unit.files.push_back(AssetFile{kLogical, sha256Hex(content), static_cast<std::uint64_t>(content.size())});
  return AssetManifest::fromUnits({unit}, kDigest);
}

}  // namespace

int main() {
  const std::filesystem::path root =
      std::filesystem::path(NITRO_ONNX_TEXT_TEST_TMP) / "asset_resolver_test_root";
  std::filesystem::remove_all(root);
  std::filesystem::create_directories(root);

  const std::string content = "jieba dictionary placeholder\n";
  writeFile(root / kLogical, content);

  {
    RootedFileAssetResolver resolver(manifestFor(content), root.string());
    AssetHandle handle = resolver.resolve(kLogical);
    check(handle.storage() == AssetStorage::FilePath, "bundle file stays a FilePath");
    check(handle.filePath() == (root / kLogical).string(), "handle carries the absolute path");
    check(handle.file().sha256 == sha256Hex(content), "handle carries the manifest identity");
    check(handle.describe().find("FilePath") != std::string::npos, "describe names the storage");

    const std::string read = handle.open()->readAll();
    check(read == content, "stream reads the whole file");

    // Second resolve hits the verification cache: the file is replaced with
    // different bytes and the resolver still hands out a handle, because a bundle
    // file cannot change under a running process. This asserts the cache exists;
    // invalidate() asserts it can be dropped.
    writeFile(root / kLogical, std::string(content.size(), 'x'));
    AssetHandle cached = resolver.resolve(kLogical);
    check(cached.open()->readAll() == std::string(content.size(), 'x'), "cached resolve skips re-hashing");

    resolver.invalidate();
    checkCode([&] { resolver.resolve(kLogical); }, TextErrorCode::AssetIntegrityMismatch, "sha256 mismatch",
              "same size, different bytes");
  }

  {
    // A truncated file must report size, not sha256: whoever reads the log has to
    // know whether they are looking at a corrupt file or the wrong version.
    const std::string shortContent = "abc";
    writeFile(root / kLogical, shortContent);
    RootedFileAssetResolver resolver(manifestFor(content), root.string());
    checkCode([&] { resolver.resolve(kLogical); }, TextErrorCode::AssetIntegrityMismatch, "size mismatch",
              "truncated file");
  }

  {
    writeFile(root / kLogical, content);
    RootedFileAssetResolver resolver(manifestFor(content), root.string());
    std::filesystem::remove(root / kLogical);
    checkCode([&] { resolver.resolve(kLogical); }, TextErrorCode::AssetNotFound, "missing file",
              "declared but absent");
  }

  {
    writeFile(root / kLogical, content);
    RootedFileAssetResolver resolver(manifestFor(content), root.string());
    checkCode([&] { resolver.resolve("dict/jieba/never-declared.utf8"); }, TextErrorCode::AssetNotFound,
              "not in the asset manifest", "logical path unknown to the manifest");
  }

  {
    // verify = false trusts the tree, which is only correct for a build that
    // verified at packaging time. It is here so the flag has a test that fails if
    // it ever starts verifying (or stops skipping).
    writeFile(root / kLogical, "wrong bytes entirely");
    RootedFileAssetResolver resolver(manifestFor(content), root.string(), /*verify=*/false);
    check(resolver.resolve(kLogical).storage() == AssetStorage::FilePath, "unverified resolve returns a handle");
  }

  {
    // Memory handles have no path; asking is a programming error, and the stream
    // must outlive the handle because it owns its own reference.
    auto bytes = std::make_shared<const std::string>("memory bytes");
    AssetHandle handle = AssetHandle::fromMemory(AssetFile{"mem/x", sha256Hex(*bytes), bytes->size()}, bytes);
    std::unique_ptr<nitro::onnx::text::assets::AssetStream> stream;
    {
      AssetHandle moved(std::move(handle));
      stream = moved.open();
      check(moved.storage() == AssetStorage::Memory, "memory storage");
      checkCode([&] { moved.filePath(); }, TextErrorCode::InvalidInput, "no file path", "filePath on Memory");
    }
    check(stream->readAll() == "memory bytes", "stream outlives its handle");
  }

  {
    // Concurrent first resolves must not race on the verification cache: four
    // threads, one path, nothing but okay results. This is the cheap stand-in for
    // the Android multi-thread gate (§5.4 step 4), which adds extraction on top.
    writeFile(root / kLogical, content);
    RootedFileAssetResolver resolver(manifestFor(content), root.string());
    std::vector<std::thread> threads;
    std::vector<int> results(4, 0);
    for (int index = 0; index < 4; ++index) {
      threads.emplace_back([&, index] {
        try {
          resolver.resolve(kLogical);
        } catch (const TextException&) {
          results[static_cast<std::size_t>(index)] = 1;
        }
      });
    }
    for (auto& thread : threads) thread.join();
    for (const int result : results) check(result == 0, "concurrent resolve");
  }

  std::filesystem::remove_all(root);
  if (failures != 0) {
    std::fprintf(stderr, "asset_resolver_test: %d failure(s)\n", failures);
    return 1;
  }
  std::printf("asset_resolver_test: ok\n");
  return 0;
}