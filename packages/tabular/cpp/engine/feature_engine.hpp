#pragma once

#include <unordered_map>
#include <vector>

#include "engine/binder.hpp"
#include "engine/calendar.hpp"
#include "engine/vocab_lookup.hpp"
#include "schema/tabular_schema.hpp"

namespace nitro::onnx::tabular::engine {

// Resolves the schema's continuous and categorical features for one batch. Raw
// rows hold boundary cells; the engine parses them, applies the supported
// single-row operators, fills missing values per the feature-level MissingSpec,
// encodes categorical cells through the loaded vocabularies, and emits one
// FeatureMatrix per batch. The binder only maps the resolved rows onto inputs.
class FeatureEngine {
 public:
  FeatureEngine(const schema::TabularSchema& schema,
                const std::unordered_map<std::string, engine::VocabLookup>& vocabs,
                const engine::ITimezoneProvider* tz = nullptr,
                bool usesFutureRows = false);

  // Resolves features for `rows`. Optional `history` rows are prepended to the
  // batch for window / period / share candidate matching (§6.7, §6.4.2);
  // feature rows are returned for `rows` only.
  FeatureMatrix compute(const std::vector<RawRow>& rows,
                        const std::vector<RawRow>* history = nullptr) const;

 private:
  const schema::TabularSchema& schema_;
  const std::unordered_map<std::string, engine::VocabLookup>& vocabs_;
  const engine::ITimezoneProvider& tz_;
  // §12.2: when true, `nearest` period matching may draw on later sibling rows;
  // otherwise candidates are restricted to the target row's past.
  bool usesFutureRows_ = false;
  // Continuous + categorical feature names in load order; index_ maps each name
  // to its column slot in the FeatureMatrix.
  std::vector<std::string> names_;
  std::unordered_map<std::string, std::size_t> index_;
};

}  // namespace nitro::onnx::tabular::engine
