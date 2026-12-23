#pragma once

#include <string_view>

#include "schema/tabular_schema.hpp"

namespace nitro::onnx::tabular::schema {

// Parses schema.json into the native schema shape (design §9.1, §8). Structure
// violations (unknown task, wrong field type, missing required field, illegal
// output kind × activation / labels rule) throw CONFIG_INVALID. Operator-specific
// parameters for the M2 window/period features are read in that phase; the M1
// parser records the operator name and source columns for every continuous
// feature.
TabularSchema parseSchema(std::string_view json, std::string_view what = "schema.json");

// Whether the schema statically depends on rows later than the target row
// (§12.2). A `batch`-scope share reads sibling rows from the same batch and may
// draw on future rows; trailing windows / prefix / history-and-self and
// one-directional period matching do not. Two-directional `nearest` is enabled
// by the manifest `usesFutureRows` flag, so it is not a static schema signal.
bool schemaUsesFutureRows(const TabularSchema& schema);

// Whether a manifest `usesFutureRows: true` has an explainable schema basis
// (§12.2): a batch-scope share, or a `nearest` alignment that the flag may
// open to two-directional matching. Used to reject an unused future-row flag
// that neither form can account for.
bool schemaAllowsFutureRows(const TabularSchema& schema);

}  // namespace nitro::onnx::tabular::schema
