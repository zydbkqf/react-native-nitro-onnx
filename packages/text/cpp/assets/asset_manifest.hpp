#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace nitro::onnx::text::assets {

// One file inside a packaged unit. `path` is package-relative POSIX, exactly as
// it appears in assets/assets-manifest.json; the platform layer decides where
// that lands (bundle resource, APK asset, share/).
struct AssetFile {
  std::string path;
  std::string sha256;  // lowercase hex, 64 characters
  std::uint64_t bytes = 0;
};

struct AssetUnit {
  std::string unit;
  std::string component;
  std::vector<std::string> languages;
  // Behaviour switches that change results (`yoFolding`, `paddingSide`, ...),
  // already flattened to `name=value` and sorted by name. They are part of the
  // manifest digest, so the runtime has to be able to report them rather than
  // validate and drop them: a switch nobody can see is worse than no switch.
  // Numbers keep their JSON literal instead of going through a double.
  std::vector<std::pair<std::string, std::string>> attributes;
  std::vector<AssetFile> files;
};

// The runtime view of assets/assets-manifest.json.
//
// Two things this deliberately does *not* do:
//   - it does not recompute `assetsManifestDigest`. That digest is JCS over the
//     whole document (RFC 8785: UTF-16 key order, ECMAScript number formatting),
//     and reimplementing it in C++ gives the project a second canonicaliser that
//     can drift from the JS one. CI verifies the digest against the file's own
//     content (`check:assets-manifest`); the runtime copies it into results and
//     logs so two builds can be told apart.
//   - it does not accept a caller-supplied hash. Expected values come from the
//     manifest only, otherwise a caller who mistypes a digest would turn an
//     integrity check into a rubber stamp.
class AssetManifest {
 public:
  // Throws TextException(ConfigInvalid, ...) naming the offending field.
  static AssetManifest parse(std::string_view json, std::string_view what = "assets-manifest.json");

  // Throws TextException(ConfigInvalid, ...) on the same rules; used directly by
  // tests that want to exercise one rule without a JSON round trip.
  static AssetManifest fromUnits(std::vector<AssetUnit> units, std::string digest);

  const std::string& digest() const { return digest_; }
  const std::vector<AssetUnit>& units() const { return units_; }

  const AssetUnit* unit(std::string_view id) const;
  // Global lookup: paths are unique across units (the generator rejects a file
  // listed by two units, since that is the same bytes packaged twice and
  // switchable from one place while still loading from the other).
  const AssetFile* file(std::string_view logicalPath) const;
  const AssetUnit* ownerOf(std::string_view logicalPath) const;

  std::uint64_t totalBytes() const;

 private:
  std::string digest_;
  std::vector<AssetUnit> units_;
  std::map<std::string, std::size_t, std::less<>> unitIndex_;
  std::map<std::string, std::size_t, std::less<>> fileToUnit_;
};

// Package-relative path rules, shared with the generator (scripts/lib/assets.mjs):
// non-empty, POSIX separators, no drive letter, no leading slash, no "." or ".."
// segment. A path that escapes the root turns into a read outside the bundle on
// one platform and a silent miss on another, so it is rejected at parse time
// rather than at open time.
bool isSafeAssetPath(std::string_view path);
bool isLowercaseSha256(std::string_view value);

}  // namespace nitro::onnx::text::assets