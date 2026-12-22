#pragma once

#include <string_view>

#include "schema/tabular_schema.hpp"

namespace nitro::onnx::tabular::package {

// Parses model-package manifest.json (design §14.1). Hashes are over raw file
// bytes; this layer only reads and validates the recorded values, it does not
// recompute them. Throws MANIFEST_INVALID on a missing/typed-wrong field,
// ASSET_PATH_ESCAPE on an illegal asset path, and ASSET_HASH_MISMATCH when a
// recorded digest is not a 64-char lowercase hex.
schema::Manifest parseManifest(std::string_view json, std::string_view what = "manifest.json");

}  // namespace nitro::onnx::tabular::package
