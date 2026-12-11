// Manifest parsing has to reject the same shapes the generator cannot produce,
// because the runtime has no other way to notice that the file it loaded is from
// a different schema generation. Each case here is one field the resolver reads.

#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "TextErrors.hpp"
#include "assets/asset_manifest.hpp"

using nitro::onnx::text::TextException;
using nitro::onnx::text::assets::AssetFile;
using nitro::onnx::text::assets::AssetManifest;
using nitro::onnx::text::assets::AssetUnit;
using nitro::onnx::text::assets::isLowercaseSha256;
using nitro::onnx::text::assets::isSafeAssetPath;

namespace {

int failures = 0;
const std::string kDigest(64, 'a');
const std::string kHash(64, 'b');

void check(bool condition, const std::string& what) {
  if (!condition) {
    std::fprintf(stderr, "FAIL %s\n", what.c_str());
    ++failures;
  }
}

template <typename Function>
void checkRejected(Function&& function, const std::string& fragment, const std::string& what) {
  try {
    function();
  } catch (const TextException& error) {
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

std::string document(const std::string& units) {
  return R"({"schemaVersion":1,"assetsManifestDigestVersion":1,"assetsManifestDigest":")" + kDigest +
         R"(","units":[)" + units + "]}";
}

std::string oneUnit(const std::string& id, const std::string& files) {
  return R"({"unit":")" + id + R"(","component":"tokenizer","languages":["zh"],)" +
         R"("files":[)" + files + "]}";
}

std::string fileEntry(const std::string& path, const std::string& sha = kHash, const std::string& bytes = "12") {
  return R"({"path":")" + path + R"(","sha256":")" + sha + R"(","bytes":)" + bytes + "}";
}

}  // namespace

int main() {
  {
    const AssetManifest manifest = AssetManifest::parse(
        document(oneUnit("dict-jieba", fileEntry("dict/jieba/a.utf8") + "," + fileEntry("dict/jieba/b.utf8"))));
    check(manifest.digest() == kDigest, "digest is copied verbatim");
    check(manifest.units().size() == 1, "one unit");
    check(manifest.unit("dict-jieba") != nullptr, "unit lookup");
    check(manifest.unit("dict-de") == nullptr, "absent unit is nullptr");
    check(manifest.file("dict/jieba/b.utf8") != nullptr, "file lookup");
    check(manifest.ownerOf("dict/jieba/b.utf8")->unit == "dict-jieba", "file owner");
    check(manifest.totalBytes() == 24, "total bytes");
  }
  {
    // Two units declaring one path: the resolver would answer with two expected
    // hashes for the same file and quietly trust whichever it saw first.
    checkRejected(
        [] {
          AssetManifest::parse(document(oneUnit("u1", fileEntry("shared/x")) + "," + oneUnit("u2", fileEntry("shared/x"))));
        },
        "also listed by unit", "same path in two units");
  }
  {
    checkRejected([&] { AssetManifest::parse(document(oneUnit("u1", fileEntry("a") + "," + fileEntry("a")))); },
                  "appears twice", "duplicate path inside a unit");
  }
  {
    checkRejected([&] { AssetManifest::parse(document(oneUnit("u1", fileEntry("a")) + "," + oneUnit("u1", fileEntry("b")))); },
                  "duplicate unit id", "duplicate unit id");
  }
  {
    checkRejected([&] { AssetManifest::parse(document(oneUnit("u1", fileEntry("../escape")))); }, "package-relative",
                  "escaping path");
  }
  {
    checkRejected([&] { AssetManifest::parse(document(oneUnit("u1", fileEntry("/abs")))); }, "package-relative",
                  "absolute path");
  }
  {
    checkRejected([&] { AssetManifest::parse(document(oneUnit("u1", fileEntry("a", "ABCDEF")))); }, "lowercase hex",
                  "non-lowercase digest");
  }
  {
    checkRejected([&] { AssetManifest::parse(document(oneUnit("u1", fileEntry("a", kHash, "0")))); }, "positive",
                  "zero bytes");
  }
  {
    checkRejected([&] { AssetManifest::parse(document(oneUnit("u1", fileEntry("a", kHash, "1.5")))); }, "integer",
                  "fractional byte count");
  }
  {
    checkRejected([&] { AssetManifest::parse(R"({"schemaVersion":2,"assetsManifestDigestVersion":1,"assetsManifestDigest":")" +
                                             kDigest + R"(","units":[]})"); },
                  "unsupported schemaVersion", "future schemaVersion");
  }
  {
    // An unknown field means the generator and the runtime disagree; ignoring it
    // would let a renamed required field pass as "absent, so old behaviour".
    checkRejected([&] {
                    AssetManifest::parse(R"({"schemaVersion":1,"assetsManifestDigestVersion":1,)" +
                                         std::string(R"("assetsManifestDigest":")") + kDigest +
                                         R"(","units":[],"extra":1})");
                  },
                  "unknown field", "unknown top-level key");
  }
  {
    checkRejected([&] {
                    AssetManifest::parse(R"({"schemaVersion":1,"assetsManifestDigestVersion":1,"assetsManifestDigest":")" +
                                         kDigest + R"("})");
                  },
                  "missing \"units\"", "missing units");
  }
  {
    checkRejected([&] { AssetManifest::parse(document("")); }, "must not be empty", "empty units");
  }
  {
    checkRejected([&] { AssetManifest::parse("not json"); }, "expected", "not JSON at all");
  }

  {
    AssetUnit unit;
    unit.unit = "u1";
    unit.component = "tokenizer";
    unit.files.push_back(AssetFile{"a/b", kHash, 3});
    const AssetManifest manifest = AssetManifest::fromUnits({unit}, kDigest);
    check(manifest.file("a/b")->bytes == 3, "fromUnits builds the index");
    checkRejected([&] { AssetManifest::fromUnits({unit}, "short"); }, "lowercase sha256", "bad digest in fromUnits");
  }

  check(isSafeAssetPath("dict/jieba/x.utf8"), "safe path");
  check(!isSafeAssetPath(""), "empty path");
  check(!isSafeAssetPath("a//b"), "empty segment");
  check(!isSafeAssetPath("./a"), "dot segment");
  check(!isSafeAssetPath("a/../b"), "parent segment");
  check(!isSafeAssetPath("C:/x"), "drive letter");
  check(!isSafeAssetPath("a\\b"), "backslash");
  check(!isSafeAssetPath("/a"), "leading slash");
  {
    // The committed manifest is what the app will read. Parsing the real file
    // catches the case where the generator and this parser drift apart without
    // anyone touching a test.
    std::ifstream stream(std::string(NITRO_ONNX_TEXT_ASSETS_DIR) + "/assets-manifest.json", std::ios::binary);
    check(static_cast<bool>(stream), "committed manifest is readable");
    const std::string text((std::istreambuf_iterator<char>(stream)), std::istreambuf_iterator<char>());
    const AssetManifest manifest = AssetManifest::parse(text);
    check(manifest.units().size() == 1, "committed manifest has one unit");
    check(manifest.unit("dict-jieba") != nullptr, "committed manifest carries dict-jieba");
    check(manifest.unit("dict-jieba")->files.size() == 2, "dict-jieba has two files");
    check(manifest.digest() == "83bac89772f8d638a7fae0e160bd52eea2ba2f5eaecb08d7dff68acc0197864b",
          "committed digest is the one the JS generator printed");
    check(manifest.totalBytes() == 5590943, "committed total bytes");
  }

  check(isLowercaseSha256(kHash), "lowercase sha");
  check(!isLowercaseSha256("ABCDEF" + std::string(58, 'a')), "uppercase sha");

  if (failures != 0) {
    std::fprintf(stderr, "asset_manifest_test: %d failure(s)\n", failures);
    return 1;
  }
  std::printf("asset_manifest_test: ok\n");
  return 0;
}