#include "assets/asset_manifest.hpp"

#include <algorithm>
#include <cctype>
#include <limits>
#include <set>
#include <utility>

#include "TextErrors.hpp"
#include "assets/json.hpp"

namespace nitro::onnx::text::assets {

namespace {

constexpr std::uint64_t kSchemaVersion = 1;
constexpr std::uint64_t kDigestVersion = 1;

// Same set as assets-manifest.schema.json's `enum`, and the same set
// capability-manifest.json uses. A unit whose component is not one of these
// cannot be mapped onto a capability, so accepting it would only move the
// failure to the first `capabilities()` call.
constexpr const char* kComponents[] = {"tokenizer", "spell", "cjk-spell", "textrank", "inflector", "lemma"};

// Same set as the schema's `enum` for `license.redistribution`.
constexpr const char* kRedistributions[] = {"allowed", "allowed-with-notice"};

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

const JsonValue& requireObject(const JsonValue& object, std::string_view key, const std::string& where) {
  const JsonValue& value = requireMember(object, key, where);
  if (!value.isObject()) invalid(where, "\"" + std::string(key) + "\" must be an object");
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

bool inSet(std::string_view value, const auto& set) {
  return std::any_of(std::begin(set), std::end(set), [&](const char* candidate) { return value == candidate; });
}

// ^[a-z0-9]+(-[a-z0-9]+)*$
bool isKebabUnitId(std::string_view value) {
  if (value.empty()) return false;
  bool previousDash = true;  // starts "after a dash", so a leading dash is rejected
  for (const char c : value) {
    if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) {
      previousDash = false;
    } else if (c == '-' && !previousDash) {
      previousDash = true;
    } else {
      return false;
    }
  }
  return !previousDash;
}

// ^[a-z]{2,3}$
bool isLanguageTag(std::string_view value) {
  if (value.size() < 2 || value.size() > 3) return false;
  return std::all_of(value.begin(), value.end(), [](char c) { return c >= 'a' && c <= 'z'; });
}

bool hasHttpsScheme(std::string_view value) { return value.size() > 8 && value.substr(0, 8) == "https://"; }

// The schema's file-path/charset rule. It is deliberately narrower than "any
// string": a path with a space, a quote or a non-ASCII byte resolves differently
// on the three platforms, and the generator rejects it too.
bool hasManifestPathChars(std::string_view value) {
  return std::all_of(value.begin(), value.end(), [](char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '.' || c == '_' ||
           c == '-' || c == '/';
  });
}

// Flattens `attributes` to `name=value`, sorted by name. Booleans become
// `true`/`false`, numbers keep their literal, strings are taken as-is: the
// report is `string[]` because a mixed-type map has no faithful Nitro shape,
// and reformatting numbers through a double would make the same manifest print
// differently on two platforms.
std::vector<std::pair<std::string, std::string>> flattenAttributes(const JsonValue& attributes,
                                                                  const std::string& where) {
  std::vector<std::pair<std::string, std::string>> flattened;
  flattened.reserve(attributes.members().size());
  for (const auto& member : attributes.members()) {
    const JsonValue& value = member.second;
    if (value.isBool()) {
      flattened.emplace_back(member.first, value.boolean() ? "true" : "false");
    } else if (value.isString()) {
      flattened.emplace_back(member.first, value.string());
    } else if (value.isNumber()) {
      flattened.emplace_back(member.first, value.numberText());
    } else {
      invalid(where, "attribute \"" + member.first + "\" must be a boolean, string or number");
    }
  }
  std::sort(flattened.begin(), flattened.end(),
            [](const auto& left, const auto& right) { return left.first < right.first; });
  return flattened;
}

void validateLicense(const JsonValue& unitJson, const std::string& where) {
  const JsonValue& license = requireObject(unitJson, "license", where);
  rejectUnknownKeys(license, {"name", "textPath", "redistribution", "notice"}, where + " license");
  if (requireString(license, "name", where + " license").empty()) {
    invalid(where + " license", "\"name\" must not be empty");
  }
  const std::string textPath = requireString(license, "textPath", where + " license");
  if (!hasManifestPathChars(textPath) || !isSafeAssetPath(textPath)) {
    invalid(where + " license", "\"textPath\" is not a package-relative POSIX path");
  }
  const std::string redistribution = requireString(license, "redistribution", where + " license");
  if (!inSet(redistribution, kRedistributions)) {
    invalid(where + " license", "\"redistribution\" must be \"allowed\" or \"allowed-with-notice\"");
  }
  if (const JsonValue* notice = license.find("notice"); notice != nullptr) {
    if (!notice->isString() || notice->string().empty()) {
      invalid(where + " license", "\"notice\" must be a non-empty string");
    }
  }
}

// The runtime never reads these fields, but a manifest missing them is not the
// manifest the generator produces, and the first symptom would be an unrelated
// failure much later. Checking shape here keeps one contract instead of two.
void validateDerivation(const JsonValue& unitJson, const std::string& where) {
  const JsonValue* derivation = unitJson.find("derivation");
  if (derivation == nullptr) return;
  const std::string derivationWhere = where + " derivation";
  if (!derivation->isObject()) invalid(derivationWhere, "must be an object");
  rejectUnknownKeys(*derivation,
                    {"sourceUrls", "sourceVersion", "sourceLicense", "generator", "manualEdits", "manualEditsNote"},
                    derivationWhere);
  const JsonValue& urls = requireArray(*derivation, "sourceUrls", derivationWhere);
  if (urls.items().empty()) invalid(derivationWhere, "\"sourceUrls\" must not be empty");
  for (const JsonValue& url : urls.items()) {
    if (!url.isString() || !hasHttpsScheme(url.string())) {
      invalid(derivationWhere, "\"sourceUrls\" entries must be https URLs");
    }
  }
  for (const std::string_view key : {"sourceVersion", "sourceLicense", "generator"}) {
    if (requireString(*derivation, key, derivationWhere).empty()) {
      invalid(derivationWhere, "\"" + std::string(key) + "\" must not be empty");
    }
  }
  const JsonValue& manualEdits = requireMember(*derivation, "manualEdits", derivationWhere);
  if (!manualEdits.isBool()) invalid(derivationWhere, "\"manualEdits\" must be a boolean");
  if (const JsonValue* note = derivation->find("manualEditsNote"); note != nullptr) {
    if (!note->isString() || note->string().empty()) {
      invalid(derivationWhere, "\"manualEditsNote\" must be a non-empty string");
    }
  }
}

}  // namespace

bool isSafeAssetPath(std::string_view path) {
  if (path.empty()) return false;
  if (path.front() == '/') return false;
  if (path.find('\\') != std::string_view::npos) return false;
  if (!hasManifestPathChars(path)) return false;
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

    const JsonValue& languagesJson = requireArray(unitJson, "languages", unitWhere);
    for (const JsonValue& languageJson : languagesJson.items()) {
      if (!languageJson.isString()) invalid(unitWhere, "\"languages\" must hold strings");
      unit.languages.push_back(languageJson.string());
    }

    // Metadata the runtime does not read. Validated here so there is one
    // contract, then dropped: keeping untrusted copies of licence text would
    // invite someone to display them without the NOTICE rules applying.
    unit.attributes = flattenAttributes(requireObject(unitJson, "attributes", unitWhere), unitWhere);
    validateLicense(unitJson, unitWhere);
    if (!hasHttpsScheme(requireString(unitJson, "sourceUrl", unitWhere))) {
      invalid(unitWhere, "\"sourceUrl\" must be an https URL");
    }
    if (requireString(unitJson, "sourceVersion", unitWhere).empty()) {
      invalid(unitWhere, "\"sourceVersion\" must not be empty");
    }
    validateDerivation(unitJson, unitWhere);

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

  if (!isLowercaseSha256(manifest.digest_)) {
    invalid("assets-manifest.json", "\"assetsManifestDigest\" is not a lowercase sha256");
  }
  if (manifest.units_.empty()) invalid("assets-manifest.json", "\"units\" must not be empty");

  // Index-based, because the map values are positions in `units_`: taking
  // `units_.size() - 1` here would point every entry at the last unit, and the
  // symptom is a wrong unit returned for every id except the last one.
  for (std::size_t unitIndex = 0; unitIndex < manifest.units_.size(); ++unitIndex) {
    const AssetUnit& unit = manifest.units_[unitIndex];
    const std::string where = "assets-manifest.json unit \"" + unit.unit + "\"";

    if (!isKebabUnitId(unit.unit)) {
      invalid("assets-manifest.json", "unit id \"" + unit.unit + "\" is not lowercase kebab-case");
    }
    if (!inSet(unit.component, kComponents)) {
      invalid(where, "unknown component \"" + unit.component + "\"");
    }
    if (unit.languages.empty()) invalid(where, "\"languages\" must not be empty");
    std::set<std::string> seenLanguages;
    for (const std::string& language : unit.languages) {
      if (!isLanguageTag(language)) invalid(where, "\"" + language + "\" is not a lowercase 2-3 letter language tag");
      if (!seenLanguages.insert(language).second) invalid(where, "\"" + language + "\" is listed twice");
    }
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
        invalid(where, "\"" + file.path + "\" is also listed by unit \"" + manifest.units_[existing->second].unit +
                           "\"");
      }
      manifest.fileToUnit_.emplace(file.path, unitIndex);
    }
    manifest.unitIndex_.emplace(unit.unit, unitIndex);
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
    for (const AssetFile& file : unit.files) {
      if (total > std::numeric_limits<std::uint64_t>::max() - file.bytes) {
        // Wrapping here would under-report the packaged size, and the number is
        // used for size-budget checks.
        invalid("assets-manifest.json", "total asset bytes overflow 64 bits");
      }
      total += file.bytes;
    }
  }
  return total;
}

}  // namespace nitro::onnx::text::assets