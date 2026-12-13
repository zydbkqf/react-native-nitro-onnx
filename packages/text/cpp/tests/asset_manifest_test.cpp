// Manifest parsing has to reject the same shapes the generator cannot produce,
// because the runtime has no other way to notice that the file it loaded is from
// a different schema generation. Each case here is one field the resolver reads,
// or one field whose absence would otherwise first show up as an unrelated
// failure much later.
//
// The multi-unit cases exist because the first version of the index pointed
// every entry at the last unit: with a single-unit manifest that bug is
// invisible, which is exactly the coverage gap a happy-path test leaves behind.

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <limits>
#include <string>
#include <utility>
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
      std::fprintf(stderr, "FAIL %s: message \"%s\" lacks \"%s\"\n", what.c_str(), message.c_str(), fragment.c_str());
      ++failures;
    }
    return;
  }
  std::fprintf(stderr, "FAIL %s: accepted\n", what.c_str());
  ++failures;
}

std::string fileEntry(const std::string& path, const std::string& sha = kHash, const std::string& bytes = "12") {
  return R"({"path":")" + path + R"(","sha256":")" + sha + R"(","bytes":)" + bytes + "}";
}

/** A complete unit: every required field the schema names is present. */
std::string unitJson(const std::string& id, const std::string& files, const std::string& component = "tokenizer",
                     const std::string& languages = R"(["zh"])") {
  return R"({"unit":")" + id + R"(","component":")" + component + R"(","languages":)" + languages +
         R"(,"attributes":{},"files":[)" + files +
         R"(],"license":{"name":"MIT","textPath":"thirdparty/x/LICENSE","redistribution":"allowed-with-notice"},)" +
         R"("sourceUrl":"https://example.test/x","sourceVersion":"v1"})";
}

std::string document(const std::string& units) {
  return R"({"schemaVersion":1,"assetsManifestDigestVersion":1,"assetsManifestDigest":")" + kDigest +
         R"(","units":[)" + units + "]}";
}

AssetFile file(const std::string& path, std::uint64_t bytes) { return AssetFile{path, kHash, bytes}; }

AssetUnit unit(const std::string& id, std::vector<AssetFile> files, std::string component = "tokenizer") {
  AssetUnit result;
  result.unit = id;
  result.component = std::move(component);
  result.languages = {"zh"};
  result.files = std::move(files);
  return result;
}

}  // namespace

int main() {
  {
    // Attributes are reported, not merely validated: flattening keeps the JSON
    // literal for numbers (a double round-trip would print 1.5 where the
    // manifest says 1.50) and sorts by name, so the array order is stable no
    // matter what order the object was written in.
    const std::string attributes = R"("attributes":{"yoFolding":false,"paddingSide":"left","ratio":1.50,"threshold":3},)";
    const AssetManifest manifest = AssetManifest::parse(document(
        std::string(R"({"unit":"paradigm-en","component":"inflector","languages":["en"],)") + attributes +
        R"("files":[)" + fileEntry("dict/en/paradigm.bin") +
        R"(],"license":{"name":"MIT","textPath":"thirdparty/x/LICENSE","redistribution":"allowed-with-notice"},)" +
        R"("sourceUrl":"https://example.test/x","sourceVersion":"v1"})"));
    const AssetUnit* parsed = manifest.unit("paradigm-en");
    check(parsed != nullptr, "attribute unit exists");
    if (parsed != nullptr) {
      const std::vector<std::pair<std::string, std::string>> expected{
          {"paddingSide", "left"}, {"ratio", "1.50"}, {"threshold", "3"}, {"yoFolding", "false"}};
      check(parsed->attributes == expected, "attributes flatten to name=value, sorted, numbers literal");
    }
  }
  {
    // Three units, because one unit cannot tell a working index from one that
    // points everything at the last element.
    const AssetManifest manifest = AssetManifest::parse(
        document(unitJson("dict-jieba", fileEntry("dict/jieba/a.utf8")) + "," +
                 unitJson("dict-spell-en", fileEntry("dict/en/en_US.dic"), "spell", R"(["en"])") + "," +
                 unitJson("paradigm-en", fileEntry("paradigm/en/verbs.json"), "inflector", R"(["en"])")));
    check(manifest.units().size() == 3, "three units");
    check(manifest.unit("dict-jieba")->unit == "dict-jieba", "first unit by id");
    check(manifest.unit("dict-spell-en")->unit == "dict-spell-en", "middle unit by id");
    check(manifest.unit("paradigm-en")->unit == "paradigm-en", "last unit by id");
    check(manifest.unit("dict-spell-en")->component == "spell", "middle unit keeps its component");
    check(manifest.unit("dict-de") == nullptr, "absent unit is nullptr");

    check(manifest.file("dict/jieba/a.utf8") != nullptr, "first file by path");
    check(manifest.file("dict/en/en_US.dic") != nullptr, "middle file by path");
    check(manifest.file("paradigm/en/verbs.json") != nullptr, "last file by path");
    check(manifest.file("paradigm/en/missing.json") == nullptr, "absent file is nullptr");

    check(manifest.ownerOf("dict/jieba/a.utf8")->unit == "dict-jieba", "first file owner");
    check(manifest.ownerOf("dict/en/en_US.dic")->unit == "dict-spell-en", "middle file owner");
    check(manifest.ownerOf("paradigm/en/verbs.json")->unit == "paradigm-en", "last file owner");
    check(manifest.ownerOf("nowhere") == nullptr, "absent owner is nullptr");
    check(manifest.totalBytes() == 36, "total bytes sums every unit");
  }
  {
    // Two units declaring one path: the resolver would answer with two expected
    // hashes for the same file and quietly trust whichever it saw first.
    checkRejected(
        [&] {
          AssetManifest::parse(document(unitJson("u1", fileEntry("shared/x")) + "," + unitJson("u2", fileEntry("shared/x"))));
        },
        "also listed by unit", "same path in two units");
  }
  {
    checkRejected([&] { AssetManifest::parse(document(unitJson("u1", fileEntry("a") + "," + fileEntry("a")))); },
                  "appears twice", "duplicate path inside a unit");
  }
  {
    checkRejected(
        [&] { AssetManifest::parse(document(unitJson("u1", fileEntry("a")) + "," + unitJson("u1", fileEntry("b")))); },
        "duplicate unit id", "duplicate unit id");
  }
  {
    // Unit ids are matched against the capability manifest and the packaging
    // switch; a typo that is merely "non-empty" produces a unit nobody can select.
    checkRejected([&] { AssetManifest::parse(document(unitJson("Dict-Jieba", fileEntry("a")))); }, "kebab-case",
                  "uppercase unit id");
    checkRejected([&] { AssetManifest::parse(document(unitJson("dict_jieba", fileEntry("a")))); }, "kebab-case",
                  "underscore unit id");
    checkRejected([&] { AssetManifest::parse(document(unitJson("dict-", fileEntry("a")))); }, "kebab-case",
                  "trailing dash");
    checkRejected([&] { AssetManifest::parse(document(unitJson("-dict", fileEntry("a")))); }, "kebab-case",
                  "leading dash");
  }
  {
    checkRejected([&] { AssetManifest::parse(document(unitJson("u1", fileEntry("a"), "Tokenizer"))); },
                  "unknown component", "component case mismatch");
  }
  {
    checkRejected([&] { AssetManifest::parse(document(unitJson("u1", fileEntry("a"), "tokenizer", "[]"))); },
                  "must not be empty", "empty languages");
    checkRejected([&] { AssetManifest::parse(document(unitJson("u1", fileEntry("a"), "tokenizer", R"(["zh-cn"])"))); },
                  "2-3 letter", "three-letter tag is not the form we accept");
    checkRejected([&] { AssetManifest::parse(document(unitJson("u1", fileEntry("a"), "tokenizer", R"(["ZH"])"))); },
                  "2-3 letter", "uppercase language");
    checkRejected(
        [&] { AssetManifest::parse(document(unitJson("u1", fileEntry("a"), "tokenizer", R"(["zh","zh"])"))); },
        "listed twice", "duplicate language");
  }
  {
    // The metadata fields are never read at runtime, but a manifest missing them
    // is not the manifest the generator produces.
    checkRejected(
        [&] {
          AssetManifest::parse(document(std::string(R"({"unit":"u1","component":"tokenizer","languages":["zh"],)") +
                                       R"("attributes":{},"files":[)" + fileEntry("a") +
                                       R"(],"sourceUrl":"https://e.test","sourceVersion":"v1"})"));
        },
        "missing \"license\"", "missing license");
    checkRejected(
        [&] {
          AssetManifest::parse(document(std::string(R"({"unit":"u1","component":"tokenizer","languages":["zh"],)") +
                                       R"("files":[)" + fileEntry("a") +
                                       R"(],"license":{"name":"MIT","textPath":"L","redistribution":"allowed"},)" +
                                       R"("sourceUrl":"https://e.test","sourceVersion":"v1"})"));
        },
        "missing \"attributes\"", "missing attributes");
    checkRejected(
        [&] {
          AssetManifest::parse(document(std::string(R"({"unit":"u1","component":"tokenizer","languages":["zh"],)") +
                                       R"("attributes":{},"files":[)" + fileEntry("a") +
                                       R"(],"license":{"name":"MIT","textPath":"L","redistribution":"allowed"},)" +
                                       R"("sourceVersion":"v1"})"));
        },
        "missing \"sourceUrl\"", "missing sourceUrl");
    checkRejected(
        [&] {
          AssetManifest::parse(document(std::string(R"({"unit":"u1","component":"tokenizer","languages":["zh"],)") +
                                       R"("attributes":{},"files":[)" + fileEntry("a") +
                                       R"(],"license":{"name":"MIT","textPath":"L","redistribution":"allowed"},)" +
                                       R"("sourceUrl":"https://e.test"})"));
        },
        "missing \"sourceVersion\"", "missing sourceVersion");
  }
  {
    // http, not https: the schema pins the scheme, and a source that cannot be
    // re-fetched over TLS is not the re-fetchable provenance §5.2 asks for.
    checkRejected(
        [&] {
          AssetManifest::parse(document(std::string(R"({"unit":"u1","component":"tokenizer","languages":["zh"],"attributes":{},)") +
                                       R"("files":[)" + fileEntry("a") +
                                       R"(],"license":{"name":"MIT","textPath":"L","redistribution":"allowed"},)" +
                                       R"("sourceUrl":"http://e.test","sourceVersion":"v1"})"));
        },
        "https URL", "http sourceUrl");
    checkRejected(
        [&] {
          AssetManifest::parse(document(std::string(R"({"unit":"u1","component":"tokenizer","languages":["zh"],"attributes":{},)") +
                                       R"("files":[)" + fileEntry("a") +
                                       R"(],"license":{"name":"MIT","textPath":"L","redistribution":"permitted"},)" +
                                       R"("sourceUrl":"https://e.test","sourceVersion":"v1"})"));
        },
        "redistribution", "unknown redistribution value");
    checkRejected(
        [&] {
          AssetManifest::parse(document(std::string(R"({"unit":"u1","component":"tokenizer","languages":["zh"],)") +
                                       R"("attributes":{"nested":{"x":1}},"files":[)" + fileEntry("a") +
                                       R"(],"license":{"name":"MIT","textPath":"L","redistribution":"allowed"},)" +
                                       R"("sourceUrl":"https://e.test","sourceVersion":"v1"})"));
        },
        "boolean, string or number", "nested attribute value");
    checkRejected(
        [&] {
          AssetManifest::parse(document(std::string(R"({"unit":"u1","component":"tokenizer","languages":["zh"],)") +
                                       R"("attributes":{},"files":[)" + fileEntry("a") +
                                       R"(],"license":{"name":"MIT","textPath":"L","redistribution":"allowed"},)" +
                                       R"("sourceUrl":"https://e.test","sourceVersion":"v1",)" +
                                       R"("derivation":{"sourceUrls":["https://e.test"],"sourceVersion":"v1",)" +
                                       R"("sourceLicense":"MIT","generator":"gen.mjs"}})"));
        },
        "manualEdits", "derivation without manualEdits");
  }
  {
    checkRejected([&] { AssetManifest::parse(document(unitJson("u1", fileEntry("../escape")))); }, "package-relative",
                  "escaping path");
    checkRejected([&] { AssetManifest::parse(document(unitJson("u1", fileEntry("/abs")))); }, "package-relative",
                  "absolute path");
    checkRejected([&] { AssetManifest::parse(document(unitJson("u1", fileEntry("a b")))); }, "package-relative",
                  "path with a space");
    checkRejected([&] { AssetManifest::parse(document(unitJson("u1", fileEntry("dict/\u8bcd\u5178.utf8")))); },
                  "package-relative", "non-ASCII path");
    checkRejected([&] { AssetManifest::parse(document(unitJson("u1", fileEntry("a", "ABCDEF")))); }, "lowercase hex",
                  "non-lowercase digest");
    checkRejected([&] { AssetManifest::parse(document(unitJson("u1", fileEntry("a", kHash, "0")))); }, "positive",
                  "zero bytes");
    checkRejected([&] { AssetManifest::parse(document(unitJson("u1", fileEntry("a", kHash, "1.5")))); }, "integer",
                  "fractional byte count");
    checkRejected([&] { AssetManifest::parse(document(unitJson("u1", ""))); }, "must not be empty", "empty files");
  }
  {
    checkRejected([&] {
      AssetManifest::parse(R"({"schemaVersion":2,"assetsManifestDigestVersion":1,"assetsManifestDigest":")" + kDigest +
                           R"(","units":[]})");
    }, "unsupported schemaVersion", "future schemaVersion");
    checkRejected([&] {
      AssetManifest::parse(R"({"schemaVersion":1,"assetsManifestDigestVersion":1,)" +
                           std::string(R"("assetsManifestDigest":")") + kDigest + R"(","units":[],"extra":1})");
    }, "unknown field", "unknown top-level key");
    checkRejected([&] {
      AssetManifest::parse(R"({"schemaVersion":1,"assetsManifestDigestVersion":1,"assetsManifestDigest":")" + kDigest +
                           R"("})");
    }, "missing \"units\"", "missing units");
    checkRejected([&] { AssetManifest::parse(document("")); }, "must not be empty", "empty units");
    checkRejected([&] { AssetManifest::parse("not json"); }, "expected", "not JSON at all");
  }
  {
    // fromUnits is the entry synthetic manifests and tests use, so the structural
    // rules hold there too rather than only on the JSON path.
    const AssetManifest manifest = AssetManifest::fromUnits({unit("u1", {file("a/b", 3), file("a/c", 4)})}, kDigest);
    check(manifest.file("a/b")->bytes == 3, "fromUnits builds the file index");
    check(manifest.ownerOf("a/c")->unit == "u1", "fromUnits builds the owner index");
    checkRejected([&] { AssetManifest::fromUnits({unit("u1", {file("a", 1)})}, "short"); }, "lowercase sha256",
                  "bad digest in fromUnits");
    checkRejected([&] { AssetManifest::fromUnits({unit("U1", {file("a", 1)})}, kDigest); }, "kebab-case",
                  "fromUnits unit id rules");
    checkRejected([&] { AssetManifest::fromUnits({unit("u1", {file("a", 1)}, "unknown")}, kDigest); },
                  "unknown component", "fromUnits component rules");
  }
  {
    // Summing byte counts wraps silently in the obvious implementation, and the
    // total drives size-budget checks.
    checkRejected(
        [&] {
          AssetUnit big = unit("u1", {file("a", std::numeric_limits<std::uint64_t>::max() / 2 + 1),
                                      file("b", std::numeric_limits<std::uint64_t>::max() / 2 + 1)});
          AssetManifest::fromUnits({big}, kDigest).totalBytes();
        },
        "overflow", "totalBytes overflow");
  }
  {
    // The committed manifest is what the app will read. Parsing the real file
    // catches the case where the generator and this parser drift apart without
    // anyone touching a test.
    std::ifstream stream(std::string(NITRO_ONNX_TEXT_ASSETS_DIR) + "/assets-manifest.json", std::ios::binary);
    check(static_cast<bool>(stream), "committed manifest is readable");
    const std::string text((std::istreambuf_iterator<char>(stream)), std::istreambuf_iterator<char>());
    const AssetManifest manifest = AssetManifest::parse(text);
    check(manifest.units().size() == 6, "committed manifest has six units");
    check(manifest.unit("dict-jieba") != nullptr, "committed manifest carries dict-jieba");
    check(manifest.unit("dict-jieba")->files.size() == 2, "dict-jieba has two files");
    check(manifest.unit("paradigm-en") != nullptr, "committed manifest carries paradigm-en");
    check(manifest.unit("paradigm-en")->files.size() == 2, "paradigm-en has two files");
    check(manifest.unit("dict-spell-en") != nullptr, "committed manifest carries dict-spell-en");
    check(manifest.unit("dict-spell-en")->files.size() == 3, "dict-spell-en has two files and a notice");
    check(manifest.unit("dict-zh-stopwords") != nullptr,
          "committed manifest carries dict-zh-stopwords");
    check(manifest.unit("dict-zh-stopwords")->files.size() == 2,
          "dict-zh-stopwords has the table and its provenance note");
    check(manifest.unit("dict-zh-confusion") != nullptr,
          "committed manifest carries dict-zh-confusion");
    check(manifest.unit("dict-zh-confusion")->files.size() == 1,
          "dict-zh-confusion is the table alone; its licence note is the shared one");
    check(manifest.unit("dict-zh-pinyin") != nullptr, "committed manifest carries dict-zh-pinyin");
    check(manifest.unit("dict-zh-pinyin")->files.size() == 1,
          "dict-zh-pinyin is the table alone; its licence note is the shared one");
    check(manifest.digest() == "d14082edcbc166a5baf817a1a02d24f00165c725b028914ae2cf7a8ba7bf4b24",
          "committed digest is the one the JS generator printed");
    check(manifest.totalBytes() == 6258951, "committed total bytes");
  }

  check(isSafeAssetPath("dict/jieba/x.utf8"), "safe path");
  check(!isSafeAssetPath(""), "empty path");
  check(!isSafeAssetPath("a//b"), "empty segment");
  check(!isSafeAssetPath("./a"), "dot segment");
  check(!isSafeAssetPath("a/../b"), "parent segment");
  check(!isSafeAssetPath("C:/x"), "drive letter");
  check(!isSafeAssetPath("a\\b"), "backslash");
  check(!isSafeAssetPath("/a"), "leading slash");
  check(!isSafeAssetPath("a b"), "space");
  check(!isSafeAssetPath("a:b"), "colon");
  check(!isSafeAssetPath("a\u00e9"), "non-ASCII byte");
  check(isLowercaseSha256(kHash), "lowercase sha");
  check(!isLowercaseSha256("ABCDEF" + std::string(58, 'a')), "uppercase sha");

  if (failures != 0) {
    std::fprintf(stderr, "asset_manifest_test: %d failure(s)\n", failures);
    return 1;
  }
  std::printf("asset_manifest_test: ok\n");
  return 0;
}