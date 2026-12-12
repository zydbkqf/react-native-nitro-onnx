// BundledAssets is the seam between "the package ships dictionaries" and "the
// component opens a file". What it has to get right is narrow but unforgiving:
//   - no bundle is a normal state, not a crash, and the message says so;
//   - the default dictionaries are the two exact files the packaged manifest
//     names, in the unit that can be dropped;
//   - everything else (verification, reuse, extraction) belongs to the resolver
//     underneath and is tested where it lives.
// The last section reads the real assets/assets-manifest.json, so renaming a
// dictionary breaks this test instead of breaking segment() on a device.

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "TextErrors.hpp"
#include "assets/asset_manifest.hpp"
#include "assets/asset_resolver.hpp"
#include "assets/bundled_assets.hpp"
#include "base/sha256.hpp"

using nitro::onnx::text::TextErrorCode;
using nitro::onnx::text::TextException;
using nitro::onnx::text::assets::AssetFile;
using nitro::onnx::text::assets::AssetManifest;
using nitro::onnx::text::assets::AssetUnit;
using nitro::onnx::text::assets::BundledAssets;
using nitro::onnx::text::assets::BundledJieba;
using nitro::onnx::text::assets::RootedFileAssetResolver;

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

// The manifest is generated from the same files, so a fixture has to fill in the
// digest the generator would have produced. Any 64 hex characters are accepted
// here: the runtime never recomputes it, and pinning a fake JCS result would test
// the fixture generator rather than this layer.
constexpr const char* kFakeDigest = "0000000000000000000000000000000000000000000000000000000000000000";

std::string sha256Of(const std::string& bytes) { return nitro::onnx::text::sha256Hex(bytes); }

void writeFile(const fs::path& path, const std::string& bytes) {
  fs::create_directories(path.parent_path());
  std::ofstream stream(path, std::ios::binary | std::ios::trunc);
  stream.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

AssetFile fileFor(const fs::path& root, const std::string& logical, const std::string& bytes) {
  writeFile(root / logical, bytes);
  AssetFile file;
  file.path = logical;
  file.bytes = bytes.size();
  file.sha256 = sha256Of(bytes);
  return file;
}

AssetManifest manifestWith(std::string unit, std::vector<AssetFile> files) {
  AssetUnit entry;
  entry.unit = std::move(unit);
  entry.component = "tokenizer";
  entry.languages = {"zh"};
  entry.files = std::move(files);
  return AssetManifest::fromUnits({std::move(entry)}, kFakeDigest);
}

void install(const AssetManifest& manifest, const fs::path& root) {
  BundledAssets::installForTesting(std::make_shared<const AssetManifest>(manifest),
                                   std::make_shared<RootedFileAssetResolver>(manifest, root.string()));
}

std::string readWholeFile(const fs::path& path) {
  std::ifstream stream(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
}

}  // namespace

int main() {
  // `_work`, not the executable's own name: NITRO_ONNX_TEXT_TEST_TMP is the build
  // directory, so naming this after the test would create a directory where the
  // binary lives and `ctest` would then report "unable to find executable".
  const fs::path tmp = fs::path(NITRO_ONNX_TEXT_TEST_TMP) / "bundled_assets_work";
  fs::remove_all(tmp);
  fs::create_directories(tmp);

  // 1. Nothing bundled: a supported configuration, and the message has to point
  //    at what the caller can do about it.
  {
    BundledAssets::resetForTesting();
    check(!BundledAssets::available(), "no bundle reports unavailable");
    check(BundledAssets::manifest() == nullptr, "no bundle has no manifest");
    check(BundledAssets::manifestDigest().empty(), "no bundle has no digest");
    check(!BundledAssets::declares(nitro::onnx::text::assets::kHeadwordListPath),
          "no bundle declares no headword list");
    checkCode([] { BundledAssets::resolve("dict/jieba/jieba.dict.utf8"); }, TextErrorCode::ConfigInvalid,
              "ships no text assets", "resolve without a bundle");
    checkCode([] { BundledAssets::jieba(); }, TextErrorCode::ConfigInvalid, "config.jieba",
              "jieba without a bundle names the config field");
  }

  // 2. A normal bundle: both dictionaries resolve to real files, the user
  //    dictionary resolves too, and an unknown path is ASSET_NOT_FOUND rather
  //    than a config error.
  {
    const fs::path root = tmp / "ok";
    std::vector<AssetFile> files;
    files.push_back(fileFor(root, "dict/jieba/jieba.dict.utf8", "main dictionary"));
    files.push_back(fileFor(root, "dict/jieba/hmm_model.utf8", "hmm model"));
    files.push_back(fileFor(root, "dict/jieba/user.dict", "user words"));
    const AssetManifest manifest = manifestWith("dict-jieba", std::move(files));
    install(manifest, root);

    check(BundledAssets::available(), "bundle reports available");
    check(BundledAssets::manifest() != nullptr, "bundle exposes its manifest");
    check(BundledAssets::manifestDigest() == kFakeDigest, "digest comes from the manifest");

    const BundledJieba jieba = BundledAssets::jieba();
    check(jieba.dict == (root / "dict/jieba/jieba.dict.utf8").string(), "dict path is rooted");
    check(jieba.hmm == (root / "dict/jieba/hmm_model.utf8").string(), "hmm path is rooted");
    check(jieba.userDict.empty(), "no user dict unless asked for");

    const BundledJieba withUser = BundledAssets::jieba("dict/jieba/user.dict");
    check(withUser.userDict == (root / "dict/jieba/user.dict").string(), "user dict path is rooted");

    check(readWholeFile(jieba.dict) == "main dictionary", "the dict path reads back its bytes");

    // The inflector's headword list: this manifest does not promise it, so the
    // analyzer degrades instead of failing. A manifest that does promise it is the
    // other state - `declares` is the whole difference, and its two answers are what
    // keep a broken package from analyzing silently without the list.
    check(!BundledAssets::declares(nitro::onnx::text::assets::kHeadwordListPath),
          "a manifest without the list does not declare it");
    check(!BundledAssets::declares("dict/en/not-there.dic"), "a path no unit owns is not declared");

    checkCode([] { BundledAssets::resolve("dict/jieba/missing.utf8"); }, TextErrorCode::AssetNotFound,
              "is not in the asset manifest", "unknown path");
  }

  // 3a. The headword-list state the inflector fails on: the unit is declared and the
  //     file is gone. That is the case `declares` has to answer "yes" for, so the
  //     inflector's load goes through resolve and reports the packaging bug instead
  //     of quietly analyzing with the table alone.
  {
    const fs::path root = tmp / "list-declared";
    const AssetManifest declared =
        manifestWith("dict-spell-en", {fileFor(root, "dict/en/en_US.dic", "focus\tS")});
    install(declared, root);
    check(BundledAssets::declares(nitro::onnx::text::assets::kHeadwordListPath),
          "a manifest with the list declares it");
    check(!BundledAssets::declares("dict/en/en_US.aff"), "a sibling file in no unit is not declared");

    const fs::path broken = tmp / "list-declared-broken";
    const AssetManifest promised =
        manifestWith("dict-spell-en", {fileFor(broken, "dict/en/en_US.dic", "focus\tS")});
    fs::remove(broken / "dict/en/en_US.dic");
    install(promised, broken);
    check(BundledAssets::declares(nitro::onnx::text::assets::kHeadwordListPath),
          "declaration survives the file disappearing");
    checkCode([] { BundledAssets::resolve(std::string(nitro::onnx::text::assets::kHeadwordListPath)); },
              TextErrorCode::AssetNotFound, "en_US.dic", "a promised file that is gone reports its path");
  }

  // 3. A manifest that lists only one of the two files: a packaging bug, and it
  //    has to name the missing path rather than fail on a file open.
  {
    const fs::path root = tmp / "half";
    const AssetManifest manifest =
        manifestWith("dict-jieba", {fileFor(root, "dict/jieba/jieba.dict.utf8", "main dictionary")});
    install(manifest, root);

    checkCode([] { BundledAssets::jieba(); }, TextErrorCode::ConfigInvalid, "hmm_model.utf8",
              "missing hmm is reported by name");
  }

  // 4. The same two files under a unit the build is allowed to drop: the default
  //    cannot depend on it, so this must be rejected even though both paths exist.
  {
    const fs::path root = tmp / "wrong-unit";
    std::vector<AssetFile> files;
    files.push_back(fileFor(root, "dict/jieba/jieba.dict.utf8", "main dictionary"));
    files.push_back(fileFor(root, "dict/jieba/hmm_model.utf8", "hmm model"));
    const AssetManifest manifest = manifestWith("dict-jieba-extra", std::move(files));
    install(manifest, root);

    checkCode([] { BundledAssets::jieba(); }, TextErrorCode::ConfigInvalid, "dict-jieba-extra",
              "defaults outside dict-jieba are rejected");
  }

  // 5. The real packaged manifest. This is the assertion that turns a rename into
  //    a red test instead of a runtime surprise on somebody's phone.
  {
    const fs::path assets = fs::path(NITRO_ONNX_TEXT_ASSETS_DIR);
    const AssetManifest manifest = AssetManifest::parse(readWholeFile(assets / "assets-manifest.json"));

    check(manifest.unit(nitro::onnx::text::assets::kBundledJiebaUnit) != nullptr,
          "the shipped manifest has the dict-jieba unit");
    for (const std::string_view path :
         {nitro::onnx::text::assets::kBundledJiebaDictPath, nitro::onnx::text::assets::kBundledJiebaHmmPath}) {
      const AssetUnit* owner = manifest.ownerOf(path);
      check(owner != nullptr && owner->unit == nitro::onnx::text::assets::kBundledJiebaUnit,
            "the shipped manifest lists " + std::string(path) + " under dict-jieba");
      check(fs::exists(fs::path(NITRO_ONNX_TEXT_TEXT_ROOT) / std::string(path)),
            "the repository contains " + std::string(path));
    }
  }

  // 6. The packaged English dictionary pair. Same rule as jieba: the names live
  //    in the header, and a rename has to fail here rather than at spell load
  //    time on a device.
  {
    const fs::path assets = fs::path(NITRO_ONNX_TEXT_ASSETS_DIR);
    const AssetManifest manifest = AssetManifest::parse(readWholeFile(assets / "assets-manifest.json"));

    check(manifest.unit(nitro::onnx::text::assets::kBundledSpellEnUnit) != nullptr,
          "the shipped manifest has the dict-spell-en unit");
    for (const std::string_view path : {nitro::onnx::text::assets::kBundledSpellEnAffPath,
                                        nitro::onnx::text::assets::kBundledSpellEnDicPath}) {
      const AssetUnit* owner = manifest.ownerOf(path);
      check(owner != nullptr && owner->unit == nitro::onnx::text::assets::kBundledSpellEnUnit,
            "the shipped manifest lists " + std::string(path) + " under dict-spell-en");
      check(fs::exists(fs::path(NITRO_ONNX_TEXT_TEXT_ROOT) / std::string(path)),
            "the repository contains " + std::string(path));
    }
    // The licence text has to travel with the bytes it licenses.
    check(fs::exists(fs::path(NITRO_ONNX_TEXT_TEXT_ROOT) / "dict/en/README-en_US.txt"),
          "the repository contains the en_US notice");
  }

  // 7. The packaged Chinese stopword table. Same rule again, and one extra: this
  //    unit is a data file whose provenance note has to travel with it, so both
  //    paths are checked against the manifest that will ship.
  {
    const fs::path assets = fs::path(NITRO_ONNX_TEXT_ASSETS_DIR);
    const AssetManifest manifest = AssetManifest::parse(readWholeFile(assets / "assets-manifest.json"));

    check(manifest.unit(nitro::onnx::text::assets::kBundledZhStopwordsUnit) != nullptr,
          "the shipped manifest has the dict-zh-stopwords unit");
    const AssetUnit* owner =
        manifest.ownerOf(nitro::onnx::text::assets::kBundledZhStopwordsPath);
    check(owner != nullptr &&
              owner->unit == nitro::onnx::text::assets::kBundledZhStopwordsUnit,
          "the shipped manifest lists the stopword table under its own unit");
    check(fs::exists(fs::path(NITRO_ONNX_TEXT_TEXT_ROOT) /
                     std::string(nitro::onnx::text::assets::kBundledZhStopwordsPath)),
          "the repository contains dict/zh/stopwords.txt");
    check(fs::exists(fs::path(NITRO_ONNX_TEXT_TEXT_ROOT) / "dict/zh/LICENSE-DATA"),
          "the repository contains the stopword table's provenance note");
  }

  BundledAssets::resetForTesting();
  if (failures != 0) {
    std::fprintf(stderr, "bundled_assets_test: %d failure(s)\n", failures);
    return 1;
  }
  std::printf("bundled_assets_test: all checks passed\n");
  return 0;
}