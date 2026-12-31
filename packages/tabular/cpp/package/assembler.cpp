#include "package/assembler.hpp"

#include <cctype>
#include <exception>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "TabularErrors.hpp"
#include "assets/json.hpp"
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

#include "package/provider_gate.hpp"

namespace nitro::onnx::tabular::package {

namespace core = ::nitro_onnx::core;
namespace ns = ::nitro_onnx::session;

namespace {

// Probe result for the requested provider, or nullopt when nothing was requested
// or the name cannot be probed at all.
//
// §16.4.12: the gate below must look at the provider this device actually enables,
// not at the request string. Core appends an unavailable EP as a no-op and falls
// back to CPU, so the name alone would refuse a dynamic-batch model that runs fine
// on CPU. The probe answers the built-in, device-level and option-validation
// questions in one go — the same admission core applies when appending the EP.
std::optional<core::ProviderInfo> probeRequestedProvider(
    const std::optional<std::string>& provider,
    const std::optional<std::unordered_map<std::string, std::string>>& options) {
  if (!provider.has_value() || provider->empty()) return std::nullopt;
  std::vector<core::ProviderOption> epOptions;
  if (options.has_value()) {
    for (const auto& [key, value] : *options) epOptions.push_back(core::ProviderOption{key, value});
  }
  try {
    return core::probeProvider(*provider, epOptions);
  } catch (const std::exception&) {
    // An unknown/broken name is reported by the session construction below with
    // its own error; it cannot be a silent XNNPACK session.
    return std::nullopt;
  }
}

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

core::SessionOptions optionsFromProvider(
    const std::optional<std::string>& provider,
    const std::optional<std::unordered_map<std::string, std::string>>& providerOptions,
    const std::optional<std::string>& profilingPrefix) {
  core::SessionOptions options;
  if (provider.has_value() && !provider->empty()) {
    std::vector<core::ProviderOption> epOptions;
    if (providerOptions.has_value()) {
      for (const auto& [key, value] : *providerOptions) {
        epOptions.push_back({key, value});
      }
    }
    options.executionProviders.push_back(core::EpPreference{*provider, false, std::move(epOptions)});
  }
  options.profilingFilePrefix = profilingPrefix;
  return options;
}

}  // namespace

AssemblyResult assemble(PackageReader reader,
                       const std::optional<ExternalSchema>& externalSchema,
                       const std::optional<std::string>& provider,
                       const std::optional<std::unordered_map<std::string, std::string>>& providerOptions,
                       const std::optional<std::string>& profilingPrefix) {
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

  std::unordered_map<std::string, std::string> assetBytes;
  for (const auto& [relPath, digest] : manifest.assets) {
    requireSafePackagePath(relPath);
    const std::string bytes = reader(relPath);
    verifyDigest(bytes, digest, relPath);
    assetBytes.emplace(relPath, bytes);
  }

  // 4. Parse the verified schema before constructing the session, so a schema
  //    structural defect surfaces before ORT work is spent.
  schema::TabularSchema schema = schema::parseSchema(schemaBytes, "schema.json");

  // §12.2: a schema that statically reads sibling future rows must declare it in
  // the manifest; the reverse mismatch (an unused flag) is rejected when no
  // batch share or `nearest` alignment can account for it.
  if (schema::schemaUsesFutureRows(schema) && !manifest.usesFutureRows) {
    throw TabularException(TabularErrorCode::ConfigInvalid,
                           "schema uses future rows (batch-scope share) but "
                           "manifest.usesFutureRows is false");
  }
  if (!schema::schemaAllowsFutureRows(schema) && manifest.usesFutureRows) {
    throw TabularException(TabularErrorCode::ConfigInvalid,
                           "manifest.usesFutureRows is true but the schema has "
                           "no batch share or nearest alignment to account for it");
  }

  // 4b. Parse the verified category vocabularies listed by the schema features.
  //     A vocab that is not registered in the manifest assets cannot be trusted.
  std::unordered_map<std::string, engine::VocabLookup> vocabs;
  for (const auto& feature : schema.categorical) {
    const std::string& vocabPath = *feature.vocab;
    const auto asset = assetBytes.find(vocabPath);
    if (asset == assetBytes.end()) {
      throw TabularException(TabularErrorCode::VocabMissing,
                             "categorical vocab \"" + vocabPath +
                                 "\" is not listed in the manifest assets");
    }
    const auto root = assets::parseJson(asset->second, vocabPath);
    vocabs.emplace(feature.name, engine::VocabLookup::parse(root));
  }

  // 5. Build the core session from the bytes and wrap it: the serialized
  //    decorator serializes runs on this single session, and the opaque handle
  //    never leaks the concrete core::Session into this package's ABI (§13).
  engine::LoadedModelSession loaded;
  try {
    auto session = std::make_shared<core::Session>(modelBytes.data(), modelBytes.size(),
                                                  optionsFromProvider(provider, providerOptions,
                                                                      profilingPrefix));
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

  // 6b. §16.4.12: a symbolic batch extent does not survive the XNNPACK EP. The
  //     gate keys on the provider that will actually be enabled, not on the
  //     requested string: `provider: "xnnpack"` on a build/device without that EP
  //     runs on CPU and must stay admitted.
  if (const auto probed = probeRequestedProvider(provider, providerOptions);
      probed.has_value() && refuseXnnpackDynamicBatch(contract.dynamicBatch, *probed)) {
    throw TabularException(TabularErrorCode::ProviderRequiresStaticBatch,
                           "provider \"" + *provider +
                               "\" resolves the symbolic batch dimension to 1, so a "
                               "dynamic-batch model returns one row; declare a static "
                               "batch schema or use another provider");
  }

  return AssemblyResult{std::move(loaded), std::move(schema), std::move(manifest),
                        std::move(contract), std::move(vocabs)};
}

}  // namespace nitro::onnx::tabular::package
