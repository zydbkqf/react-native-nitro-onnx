#include "package/manifest.hpp"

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
    throw TabularException(TabularErrorCode::AssetHashMismatch,
                           "manifest: \"" + std::string(key) + "\" is not a lowercase sha256");
  }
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
    manifest.schemaRevision = revision->string();
  } else if (const auto* legacy = root.find("revision"); legacy != nullptr && !legacy->isNull()) {
    if (!legacy->isString()) invalid("\"revision\" must be a string");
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
      throw TabularException(TabularErrorCode::AssetHashMismatch,
                             "manifest: asset \"" + path + "\" digest is not a lowercase sha256");
    }
    manifest.assets.emplace_back(path, digest.string());
  }
  return manifest;
}

}  // namespace nitro::onnx::tabular::package
