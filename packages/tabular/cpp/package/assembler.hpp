#pragma once

#include <functional>
#include <optional>
#include <string>
#include <unordered_map>

#include "engine/contract.hpp"
#include "engine/calendar.hpp"
#include "engine/loaded_model.hpp"
#include "engine/vocab_lookup.hpp"
#include "schema/tabular_schema.hpp"

namespace nitro::onnx::tabular::package {

// Reads raw bytes for a package-relative resource. A missing resource reports it
// through a TabularException(ASSET_MISSING); platform read failures map to
// MODEL_LOAD_FAILED. The reader resolves the relative name against the already
// materialized package root; the assembler only passes path-sanitized names.
using PackageReader = std::function<std::string(const std::string& relPath)>;

// An externally supplied schemaSource (design §5.2): the platform already
// resolved the ModelPath and handed over raw bytes. They must still match the
// manifest's recorded schemaSha256 before use; the bytes are a verified copy,
// not an override.
struct ExternalSchema {
  std::string bytes;
};

// Everything a loaded package carries into the engine.
struct AssemblyResult {
  engine::LoadedModelSession model;
  schema::TabularSchema schema;
  schema::Manifest manifest;
  engine::ResolvedContract contract;
  // Category vocabularies indexed by categorical feature name, parsed from the
  // verified package assets during assembly.
  std::unordered_map<std::string, engine::VocabLookup> vocabs;
  // Platform timezone adapter resolved from the schema calendar IANA id by the
  // platform leaf; an explicit id outside the embedded subset raises
  // TIMEZONE_UNSUPPORTED at load, so a null slot only means no calendar timezone
  // was configured (legacy host default). Held here so the engine's raw
  // reference stays valid per session.
  std::shared_ptr<engine::ITimezoneProvider> tzProvider;
};

// Assembles one loaded package from bytes returned by `reader`: manifest parse,
// raw-byte sha256 verification (schema / model / listed assets), schema parse,
// core Session construction and the metadata↔schema contract check (§14.1,
// §8). Throws a coded TabularException on any failure. The platform layer owns
// root resolution, materialization to the session-private cache and this reader's
// backing file system; this layer never opens a path directly.
AssemblyResult assemble(PackageReader reader,
                       const std::optional<ExternalSchema>& externalSchema,
                       const std::optional<std::string>& provider,
                       const std::optional<std::unordered_map<std::string, std::string>>& providerOptions,
                       const std::optional<std::string>& profilingPrefix);

}  // namespace nitro::onnx::tabular::package
