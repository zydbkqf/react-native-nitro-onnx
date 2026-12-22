#include "package/assembler.hpp"

#include <string>
#include <utility>
#include <vector>

#include "TabularErrors.hpp"
#include "base/sha256.hpp"
#include "engine/contract.hpp"
#include "engine/error_mapping.hpp"
#include "package/manifest.hpp"
#include "package/path_safety.hpp"
#include "schema/schema_parser.hpp"

#include "nitro_onnx/core/ep.hpp"
#include "nitro_onnx/core/error.hpp"
#include "nitro_onnx/core/session.hpp"
#include "nitro_onnx/core/session_options.hpp"
#include "nitro_onnx/session/native_session.hpp"
#include "nitro_onnx/session/serialized_session.hpp"

namespace nitro::onnx::tabular::package {

namespace core = ::nitro_onnx::core;
namespace ns = ::nitro_onnx::session;

namespace {

// Raw-byte digest check (§14.1): hashes are over the file bytes, never a
// re-serialized JSON object. A recorded digest that is not a valid 64-char
// lowercase hex is a manifest defect; a digest that does not match the bytes is
// an asset tamper / packaging mismatch.
void verifyDigest(const std::string& bytes, const std::string& recorded,
                  const std::string& what) {
  if (recorded.empty()) {
    throw TabularException(TabularErrorCode::ManifestInvalid, what + " has no recorded digest");
  }
  if (!isLowercaseSha256(recorded)) {
    throw TabularException(TabularErrorCode::ManifestInvalid, what + " digest is not a sha256");
  }
  const std::string actual = sha256Hex(bytes);
  if (actual != recorded) {
    throw TabularException(TabularErrorCode::AssetHashMismatch, what + " sha256 does not match manifest");
  }
}

core::SessionOptions optionsFromProvider(const std::optional<std::string>& provider) {
  core::SessionOptions options;
  if (provider.has_value() && !provider->empty()) {
    options.executionProviders.push_back(core::EpPreference{*provider, false, {}});
  }
  return options;
}

}  // namespace

AssemblyResult assemble(PackageReader reader,
                       const std::optional<ExternalSchema>& externalSchema,
                       const std::optional<std::string>& provider) {
  // 1. Manifest first: it is the index that names and verifies every other
  //    package artifact (§14.1).
  const std::string manifestBytes = reader("manifest.json");
  schema::Manifest manifest = parseManifest(manifestBytes, "manifest.json");

  // 2. Schema bytes: the package copy, or the verified external schemaSource
  //    copy. Either way the recorded digest gates the bytes before parse.
  const std::string schemaBytes =
      externalSchema.has_value() ? externalSchema->bytes : reader("schema.json");
  verifyDigest(schemaBytes, manifest.schemaSha256, "schema.json");

  // 3. Model bytes and the listed vocab/asset digests.
  const std::string modelRel =
      manifest.modelFile.empty() ? "model.onnx" : manifest.modelFile;
  requireSafePackagePath(modelRel);
  const std::string modelBytes = reader(modelRel);
  verifyDigest(modelBytes, manifest.modelSha256, modelRel);

  for (const auto& [relPath, digest] : manifest.assets) {
    requireSafePackagePath(relPath);
    const std::string assetBytes = reader(relPath);
    verifyDigest(assetBytes, digest, relPath);
  }

  // 4. Parse the verified schema before constructing the session, so a schema
  //    structural defect surfaces before ORT work is spent.
  schema::TabularSchema schema = schema::parseSchema(schemaBytes, "schema.json");

  // 5. Build the core session from the bytes and wrap it: the serialized
  //    decorator serializes runs on this single session, and the opaque handle
  //    never leaks the concrete core::Session into this package's ABI (§13).
  engine::LoadedModelSession loaded;
  try {
    auto session = std::make_shared<core::Session>(modelBytes.data(), modelBytes.size(),
                                                  optionsFromProvider(provider));
    loaded.metadata = session->metadata();
    loaded.session = ns::serializedSession(ns::coreBackedSession(std::move(session)));
  } catch (const core::Error& error) {
    throw TabularException(engine::tabularCodeForCoreError(error.code(), engine::ErrorStage::Load),
                           error.what());
  } catch (const std::exception& error) {
    throw TabularException(TabularErrorCode::ModelLoadFailed, error.what());
  }

  // 6. Contract check against the loaded model's real metadata (§8).
  engine::ResolvedContract contract = engine::resolveContract(schema, loaded.metadata);

  return AssemblyResult{std::move(loaded), std::move(schema), std::move(manifest),
                        std::move(contract)};
}

}  // namespace nitro::onnx::tabular::package
