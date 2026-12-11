#include "assets/asset_manifest.hpp"

#include <algorithm>
#include <cctype>
#include <set>
#include <utility>

#include "TextErrors.hpp"
#include "assets/json.hpp"

namespace nitro::onnx::text::assets {

namespace {

constexpr std::uint64_t kSchemaVersion = 1;
constexpr std::uint64_t kDigestVersion = 1;

[[noreturn]] void invalid(const std::string& what, const std::string& message) {
  throw TextException(TextErrorCode::ConfigInvalid, what + ": " + message);
}

const JsonValue& requireMember(const JsonValue& object, std::string_view key, const std::string& where) {
  const JsonValue* value = object.find(key);
  if (value == nullptr) invalid(where, "missing \"" + std::string(key) + "\"");
  return *value;
}

std::string requireString(const JsonValue& object, std::string_view key, const std::string& where) {
  const JsonValue& value = requireMember(object, key, where);
  if (!value.isString()) invalid(where, "\"" + std::string(key) + "\" must be a string");
  return value.string();
}

std::uint64_t requireUint64(const JsonValue& object, std::string_view key, const std::string& where) {
  const JsonValue& value = requireMember(object, key, where);
  if (!value.isNumber()) invalid(where, "\"" + std::string(key) + "\" must be an integer");
  try {
    return value.uint64();
  } catch (const TextException& error) {
    invalid(where, "\"" + std::string(key) + "\" " + error.what());
  }
}

const JsonValue& requireArray(const JsonValue& object, std::string_view key, const std::string& where) {
  const JsonValue& value = requireMember(object, key, where);
  if (!value.isArray()) invalid(where, "\"" + std::string(key) + "\" must be an array");
  return value;
}

// Unknown keys are rejected rather than ignored: the manifest is generated, so
// an unknown key means the runtime and the generator disagree about the schema,
// and the field the runtime needs may have been renamed rather than added.
void rejectUnknownKeys(const JsonValue& object, std::initializer_list<std::string_view> allowed,
                       const std::string& where) {
  for (const auto& member : object.members()) {
    const bool known = std::any_of(allowed.begin(), allowed.end(),
                                   [&](std::string_view key) { return key == member.first; });
    if (!known) invalid(where, "unknown field \"" + member.first + "\"");
  }
}

}  // namespace

bool isSafeAssetPath(std::string_view path) {
  if (path.empty()) return false;
  if (path.front() == '/') return false;
  if (path.find('\\') != std::string_view::npos) return false;
  if (path.size() >= 2 && std::isalpha(static_cast<unsigned char>(path[0])) && path[1] == ':') return false;
  std::size_t start = 0;
  while (true) {
    const std::size_t slash = path.find('/', start);
    const std::string_view segment =
        slash == std::string_view::npos ? path.substr(start) : path.substr(start, slash - start);
    if (segment.empty() || segment == "." || segment == "..") return false;
    if (slash == std::string_view::npos) break;
    start = slash + 1;
  }
  return true;
}

bool isLowercaseSha256(std::string_view value) {
  if (value.size() != 64) return false;
  return std::all_of(value.begin(), value.end(), [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); });
}

AssetManifest AssetManifest::parse(std::string_view json, std::string_view what) {
  const std::string wherePrefix(what);
  const JsonValue document = parseJson(json, what);
  if (!document.isObject()) invalid(wherePrefix, "the document must be an object");
  rejectUnknownKeys(document, {"schemaVersion", "assetsManifestDigestVersion", "assetsManifestDigest", "units"},
                    wherePrefix);

  const auto schemaVersion = requireUint64(document, "schemaVersion", wherePrefix);
  if (schemaVersion != kSchemaVersion) {
    invalid(wherePrefix, "unsupported schemaVersion " + std::to_string(schemaVersion) + " (expected 1)");
  }
  const auto digestVersion = requireUint64(document, "assetsManifestDigestVersion", wherePrefix);
  if (digestVersion != kDigestVersion) {
    invalid(wherePrefix, "unsupported assetsManifestDigestVersion " + std::to_string(digestVersion) + " (expected 1)");
  }
  const std::string digest = requireString(document, "assetsManifestDigest", wherePrefix);
  if (!isLowercaseSha256(digest)) invalid(wherePrefix, "\"assetsManifestDigest\" is not a lowercase sha256");

  const JsonValue& unitsJson = requireArray(document, "units", wherePrefix);
  if (unitsJson.items().empty()) invalid(wherePrefix, "\"units\" must not be empty");

  std::vector<AssetUnit> units;
  units.reserve(unitsJson.items().size());
  for (const JsonValue& unitJson : unitsJson.items()) {
    if (!unitJson.isObject()) invalid(wherePrefix, "every unit must be an object");
    const std::string unitId = requireString(unitJson, "unit", wherePrefix);
    const std::string unitWhere = wherePrefix + " unit \"" + unitId + "\"";
    rejectUnknownKeys(unitJson,
                      {"unit", "component", "languages", "attributes", "files", "license", "sourceUrl", "sourceVersion",
                       "derivation"},
                      unitWhere);

    AssetUnit unit;
    unit.unit = unitId;
    unit.component = requireString(unitJson, "component", unitWhere);

    for (const JsonValue& languageJson : requireArray(unitJson, "languages", unitWhere).items()) {
      if (!languageJson.isString()) invalid(unitWhere, "\"languages\" must hold strings");
      unit.languages.push_back(languageJson.string());
    }

    const JsonValue& filesJson = requireArray(unitJson, "files", unitWhere);
    if (filesJson.items().empty()) invalid(unitWhere, "\"files\" must not be empty");
    for (const JsonValue& fileJson : filesJson.items()) {
      if (!fileJson.isObject()) invalid(unitWhere, "every file must be an object");
      rejectUnknownKeys(fileJson, {"path", "sha256", "bytes"}, unitWhere + " file");
      AssetFile file;
      file.path = requireString(fileJson, "path", unitWhere + " file");
      file.sha256 = requireString(fileJson, "sha256", unitWhere + " file");
      file.bytes = requireUint64(fileJson, "bytes", unitWhere + " file");
      unit.files.push_back(std::move(file));
    }
    units.push_back(std::move(unit));
  }

  return fromUnits(std::move(units), digest);
}

AssetManifest AssetManifest::fromUnits(std::vector<AssetUnit> units, std::string digest) {
  AssetManifest manifest;
  manifest.digest_ = std::move(digest);
  manifest.units_ = std::move(units);

  if (!isLowercaseSha256(manifest.digest_)) invalid("assets-manifest.json", "\"assetsManifestDigest\" is not a lowercase sha256");
  if (manifest.units_.empty()) invalid("assets-manifest.json", "\"units\" must not be empty");

  for (const AssetUnit& unit : manifest.units_) {
    const std::string where = "assets-manifest.json unit \"" + unit.unit + "\"";
    if (unit.unit.empty()) invalid("assets-manifest.json", "a unit has an empty id");
    if (unit.component.empty()) invalid(where, "\"component\" must not be empty");
    if (unit.files.empty()) invalid(where, "\"files\" must not be empty");
    if (manifest.unitIndex_.count(unit.unit) != 0) invalid(where, "duplicate unit id");

    std::set<std::string> seenInUnit;
    for (const AssetFile& file : unit.files) {
      if (!isSafeAssetPath(file.path)) {
        invalid(where, "\"" + file.path + "\" is not a package-relative POSIX path");
      }
      if (!isLowercaseSha256(file.sha256)) invalid(where, "\"" + file.path + "\": sha256 is not lowercase hex");
      if (file.bytes == 0) invalid(where, "\"" + file.path + "\": bytes must be positive");
      if (!seenInUnit.insert(file.path).second) invalid(where, "\"" + file.path + "\" appears twice");

      const auto existing = manifest.fileToUnit_.find(file.path);
      if (existing != manifest.fileToUnit_.end()) {
        invalid(where, "\"" + file.path + "\" is also listed by unit \"" +
                           manifest.units_[existing->second].unit + "\"");
      }
      manifest.fileToUnit_.emplace(file.path, manifest.units_.size() - 1);
    }
    manifest.unitIndex_.emplace(unit.unit, manifest.units_.size() - 1);
  }

  // A file that differs between two units is one path with two expected hashes:
  // the resolver would have to pick one, and the loser's capability silently
  // reads the winner's bytes. Caught above; this comment records why.
  return manifest;
}

const AssetUnit* AssetManifest::unit(std::string_view id) const {
  const auto found = unitIndex_.find(id);
  return found == unitIndex_.end() ? nullptr : &units_[found->second];
}

const AssetFile* AssetManifest::file(std::string_view logicalPath) const {
  const auto found = fileToUnit_.find(logicalPath);
  if (found == fileToUnit_.end()) return nullptr;
  const AssetUnit& owner = units_[found->second];
  for (const AssetFile& file : owner.files) {
    if (file.path == logicalPath) return &file;
  }
  return nullptr;
}

const AssetUnit* AssetManifest::ownerOf(std::string_view logicalPath) const {
  const auto found = fileToUnit_.find(logicalPath);
  return found == fileToUnit_.end() ? nullptr : &units_[found->second];
}

std::uint64_t AssetManifest::totalBytes() const {
  std::uint64_t total = 0;
  for (const AssetUnit& unit : units_) {
    for (const AssetFile& file : unit.files) total += file.bytes;
  }
  return total;
}

}  // namespace nitro::onnx::text::assets