#include "package/manifest.hpp"

#include <cstdint>
#include <limits>

#include "TabularErrors.hpp"
#include "assets/json.hpp"
#include "package/path_safety.hpp"

namespace nitro::onnx::tabular::package {

namespace {

[[noreturn]] void invalid(const std::string& message) {
  throw TabularException(TabularErrorCode::ManifestInvalid, "manifest: " + message);
}

const assets::JsonValue* requireField(const assets::JsonValue& object, std::string_view key) {
  const auto* value = object.find(key);
  if (value == nullptr) invalid("missing field \"" + std::string(key) + "\"");
  return value;
}

std::string requireString(const assets::JsonValue& object, std::string_view key) {
  const auto* value = requireField(object, key);
  if (!value->isString()) invalid("\"" + std::string(key) + "\" must be a string");
  if (value->string().empty()) invalid("\"" + std::string(key) + "\" must not be empty");
  return value->string();
}

bool requireBool(const assets::JsonValue& object, std::string_view key) {
  const auto* value = requireField(object, key);
  if (!value->isBool()) invalid("\"" + std::string(key) + "\" must be a boolean");
  return value->boolean();
}

void requireDigest(const assets::JsonValue& object, std::string_view key) {
  const auto value = requireString(object, key);
  if (!isLowercaseSha256(value)) {
    invalid("\"" + std::string(key) + "\" is not a lowercase sha256");
  }
}

// Non-negative integer fitting size_t. `assets::JsonValue::uint64()` already
// rejects fractions, exponents and signs, but it throws ConfigInvalid; the
// manifest reports its own code, so the failure is re-raised as ManifestInvalid.
std::uint64_t requireUint(const assets::JsonValue& object, std::string_view key) {
  const auto* value = requireField(object, key);
  if (!value->isNumber()) invalid("\"" + std::string(key) + "\" must be an integer");
  std::uint64_t number = 0;
  try {
    number = value->uint64();
  } catch (const TabularException&) {
    invalid("\"" + std::string(key) + "\" is not a non-negative integer");
  }
  if (number > std::numeric_limits<std::size_t>::max()) {
    invalid("\"" + std::string(key) + "\" does not fit a size_t");
  }
  return number;
}

// §11.4 part ③: optional `part3Estimate` object carrying the model-level
// activation coefficient. Absence is meaningful (unknown coefficient, existing
// admission unchanged), so it is accepted silently; anything present must be
// fully valid — a half-filled or misspelled object is rejected rather than
// silently degrading to "unknown".
schema::Part3Estimate parsePart3Estimate(const assets::JsonValue& root) {
  schema::Part3Estimate estimate;
  const auto* node = root.find("part3Estimate");
  if (node == nullptr || node->isNull()) {
    return estimate;
  }
  if (!node->isObject()) invalid("\"part3Estimate\" must be an object");

  constexpr std::string_view kSupportedMethod = "onnx-live-tensor-v1";
  constexpr std::uint64_t kSupportedVersion = 1;

  for (const auto& [key, unused] : node->members()) {
    (void)unused;
    if (key != "version" && key != "method" && key != "kind" && key != "bytesPerRow" &&
        key != "fixedBytes") {
      invalid("\"part3Estimate\" has unknown field \"" + key + "\"");
    }
  }

  const auto version = requireUint(*node, "version");
  if (version != kSupportedVersion) {
    invalid("\"part3Estimate.version\" " + std::to_string(version) + " is not supported (expected " +
            std::to_string(kSupportedVersion) + ")");
  }
  const auto method = requireString(*node, "method");
  if (method != kSupportedMethod) {
    invalid("\"part3Estimate.method\" \"" + method + "\" is not supported (expected \"" +
            std::string(kSupportedMethod) + "\")");
  }
  const auto kind = requireString(*node, "kind");
  if (kind == "per-row") {
    estimate.kind = schema::Part3Estimate::Kind::PerRow;
  } else if (kind == "fixed") {
    estimate.kind = schema::Part3Estimate::Kind::Fixed;
  } else {
    invalid("\"part3Estimate.kind\" must be \"per-row\" or \"fixed\"");
  }

  // The dimension that scales with the batch is required for the kind; the other
  // term defaults to 0 so a linear or a pure-fixed estimate both stay short.
  const bool isPerRow = estimate.kind == schema::Part3Estimate::Kind::PerRow;
  if (!isPerRow) {
    // A fixed export has no row term, but a stray one would silently skew the
    // estimate at admission, so it is rejected instead of ignored.
    if (node->find("bytesPerRow") != nullptr) {
      invalid("\"part3Estimate.bytesPerRow\" is not allowed with kind \"fixed\"");
    }
    estimate.fixedBytes = static_cast<std::size_t>(requireUint(*node, "fixedBytes"));
  } else {
    estimate.bytesPerRow = static_cast<std::size_t>(requireUint(*node, "bytesPerRow"));
    if (const auto* fixed = node->find("fixedBytes"); fixed != nullptr && !fixed->isNull()) {
      estimate.fixedBytes = static_cast<std::size_t>(requireUint(*node, "fixedBytes"));
    }
  }

  estimate.present = true;
  estimate.version = static_cast<int>(version);
  estimate.method = method;
  return estimate;
}

}  // namespace

schema::Manifest parseManifest(std::string_view json, std::string_view what) {
  const auto root = assets::parseJson(json, what);
  if (!root.isObject()) invalid("document must be an object");

  schema::Manifest manifest;
  // `schemaRevision` is the contract name (§14.1); `revision` is the short form
  // emitted by the spike export script, accepted as a fallback here.
  if (const auto* revision = root.find("schemaRevision"); revision != nullptr && !revision->isNull()) {
    if (!revision->isString()) invalid("\"schemaRevision\" must be a string");
    if (revision->string().empty()) invalid("\"schemaRevision\" must not be empty");
    manifest.schemaRevision = revision->string();
  } else if (const auto* legacy = root.find("revision"); legacy != nullptr && !legacy->isNull()) {
    if (!legacy->isString()) invalid("\"revision\" must be a string");
    if (legacy->string().empty()) invalid("\"revision\" must not be empty");
    manifest.schemaRevision = legacy->string();
  } else {
    invalid("missing field \"schemaRevision\"");
  }
  requireDigest(root, "schemaSha256");
  manifest.schemaSha256 = root.find("schemaSha256")->string();
  requireDigest(root, "modelSha256");
  manifest.modelSha256 = root.find("modelSha256")->string();
  if (const auto* modelFile = root.find("modelFile");
      modelFile != nullptr && !modelFile->isNull()) {
    if (!modelFile->isString()) invalid("\"modelFile\" must be a string");
    manifest.modelFile = modelFile->string();
  }
  manifest.usesFutureRows = requireBool(root, "usesFutureRows");

  const auto* assets = requireField(root, "assets");
  if (!assets->isObject()) invalid("\"assets\" must be an object");
  for (const auto& [path, digest] : assets->members()) {
    requireSafePackagePath(path);
    if (!digest.isString() || !isLowercaseSha256(digest.string())) {
      invalid("asset \"" + path + "\" digest is not a lowercase sha256");
    }
    manifest.assets.emplace_back(path, digest.string());
  }
  manifest.part3Estimate = parsePart3Estimate(root);
  return manifest;
}

}  // namespace nitro::onnx::tabular::package
