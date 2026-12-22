#pragma once

#include <unordered_map>
#include <vector>

#include "engine/binder.hpp"
#include "engine/vocab_lookup.hpp"
#include "schema/tabular_schema.hpp"

namespace nitro::onnx::tabular::engine {

// Resolves the schema's continuous and categorical features for one batch. Raw
// rows hold boundary cells; the engine parses them, applies the supported
// single-row operators, fills missing values per the feature-level MissingSpec,
// encodes categorical cells through the loaded vocabularies, and emits one
// FeatureRow per input row. The binder only maps the resolved rows onto inputs.
class FeatureEngine {
 public:
  FeatureEngine(const schema::TabularSchema& schema,
                const std::unordered_map<std::string, engine::VocabLookup>& vocabs);

  std::vector<FeatureRow> compute(const std::vector<RawRow>& rows) const;

 private:
  const schema::TabularSchema& schema_;
  const std::unordered_map<std::string, engine::VocabLookup>& vocabs_;
};

}  // namespace nitro::onnx::tabular::engine
