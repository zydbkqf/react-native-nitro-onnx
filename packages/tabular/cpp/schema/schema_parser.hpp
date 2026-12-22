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

}  // namespace nitro::onnx::tabular::schema
