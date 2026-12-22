#pragma once

#include <vector>

#include "engine/binder.hpp"
#include "schema/tabular_schema.hpp"

namespace nitro::onnx::tabular::engine {

// Resolves the schema's continuous features for one batch. Raw rows hold boundary
// cells; the engine parses them, applies the supported single-row operators,
// fills missing values per the feature-level MissingSpec, and emits one
// FeatureRow per input row. The binder only maps the resolved rows onto inputs.
class FeatureEngine {
 public:
  explicit FeatureEngine(const schema::TabularSchema& schema);

  std::vector<FeatureRow> compute(const std::vector<RawRow>& rows) const;

 private:
  const schema::TabularSchema& schema_;
};

}  // namespace nitro::onnx::tabular::engine
