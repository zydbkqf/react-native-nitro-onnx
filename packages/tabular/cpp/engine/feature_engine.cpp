#include "engine/feature_engine.hpp"

#include <algorithm>
#include <cmath>
#include <optional>
#include <utility>

#include "TabularErrors.hpp"
#include "engine/cell.hpp"

namespace nitro::onnx::tabular::engine {

namespace {

[[noreturn]] void reject(TabularErrorCode code, const std::string& message) {
  throw TabularException(code, message);
}

// Resolves one source cell for a numeric feature. Returns true with `out` set
// when present; false when the cell is missing; throws on a type mismatch.
bool resolveSource(const RawRow& row, const std::string& feature, const std::string& source,
                   double& out) {
  const auto it = row.find(source);
  if (it == row.end()) return false;
  double parsed = 0.0;
  const auto result = parseNumericCell(it->second, parsed);
  if (result == CellParseResult::Ok) {
    out = parsed;
    return true;
  }
  if (result == CellParseResult::Missing) return false;
  reject(TabularErrorCode::SchemaTypeMismatch,
         "feature \"" + feature + "\" source \"" + source + "\" has a non-numeric value");
}

// Feature-level fill (§5.9): applied once after the operator produced a missing
// value, and again after a transform produced a missing value. Without a spec the
// feature stays absent and the binder rejects the row at binding time.
std::optional<double> fillFromSpec(const schema::ContinuousFeature& feature) {
  if (!feature.missing) return std::nullopt;
  const auto& spec = *feature.missing;
  const double value = spec.kind == schema::MissingKind::Fixed ? spec.value : spec.trainingMean;
  if (!std::isfinite(value)) {
    reject(TabularErrorCode::NonFiniteValue,
           "feature \"" + feature.name + "\" missing fill value is not finite");
  }
  return value;
}

// Applies one ordered transform entry. Returns the transformed value, or
// std::nullopt when the transform produced a missing value (log1p onInvalid:
// missing); a reject-policy violation throws FeatureInvalid.
std::optional<double> applyTransform(const schema::TransformSpec& transform, double value) {
  switch (transform.kind) {
    case schema::TransformKind::Log1p:
      if (value <= -1.0) {
        if (transform.onInvalid == schema::InvalidPolicy::Missing) return std::nullopt;
        reject(TabularErrorCode::FeatureInvalid, "log1p domain requires x > -1");
      }
      return std::log1p(value);
    case schema::TransformKind::Clip:
      return std::clamp(value, transform.min, transform.max);
    case schema::TransformKind::Standard:
      return (value - transform.mean) / transform.std;
    case schema::TransformKind::MinMax:
      return (value - transform.min) / (transform.max - transform.min);
  }
  return value;
}

// The refs a feature depends on. Legacy `source` names raw columns; the new
// `inputs` array carries an explicit kind (§5.10).
std::vector<schema::FeatureRef> featureRefs(const schema::ContinuousFeature& feature) {
  std::vector<schema::FeatureRef> refs;
  if (feature.inputs) {
    refs = *feature.inputs;
  } else {
    for (const auto& source : feature.source) {
      refs.push_back({schema::RefKind::Column, source});
    }
  }
  return refs;
}

// Resolves one dependency for the current row. A `column` ref reads the raw row;
// a `feature` ref reads an already-computed value in the FeatureRow. Returns
// nullopt when the dependency is absent (missing); throws on a type mismatch.
std::optional<double> resolveDependency(const schema::FeatureRef& ref, const RawRow& row,
                                        const FeatureRow& featureRow,
                                        const std::string& featureName) {
  if (ref.kind == schema::RefKind::Feature) {
    const auto it = featureRow.find(ref.name);
    if (it == featureRow.end()) return std::nullopt;
    return it->second;
  }
  double out = 0.0;
  if (!resolveSource(row, featureName, ref.name, out)) return std::nullopt;
  return out;
}

// Computes the operator result from already-resolved input values. std::nullopt
// means the operator produced a missing value; a reject-policy violation throws.
std::optional<double> computeOperator(const schema::ContinuousFeature& feature,
                                      const std::vector<double>& inputs) {
  if (feature.op == "raw") {
    return inputs[0];
  }

  if (feature.op == "difference") {
    return inputs[0] - inputs[1];
  }

  if (feature.op == "ratio" || feature.op == "unit_price") {
    const double numerator = inputs[0];
    const double divisor = inputs[1];
    const auto& policy = feature.denominator.value_or(schema::DenominatorPolicy{});
    if (divisor == 0.0) {
      if (policy.zero == schema::DenomZero::Missing) return std::nullopt;
      reject(TabularErrorCode::FeatureInvalid,
             "feature \"" + feature.name + "\" has a zero divisor (reject policy)");
    }
    if (divisor < 0.0 && policy.negative == schema::DenomNegative::Reject) {
      reject(TabularErrorCode::FeatureInvalid,
             "feature \"" + feature.name + "\" has a negative divisor (reject policy)");
    }
    return numerator / divisor;
  }

  reject(TabularErrorCode::TransformInvalid,
         "operator \"" + feature.op + "\" is not implemented in this slice");
}

}  // namespace

FeatureEngine::FeatureEngine(
    const schema::TabularSchema& schema,
    const std::unordered_map<std::string, engine::VocabLookup>& vocabs)
    : schema_(schema), vocabs_(vocabs) {}

std::vector<FeatureRow> FeatureEngine::compute(const std::vector<RawRow>& rows) const {
  std::unordered_map<std::string, const schema::ContinuousFeature*> byName;
  for (const auto& feature : schema_.continuous) byName.emplace(feature.name, &feature);

  std::vector<FeatureRow> out;
  out.reserve(rows.size());
  for (const auto& row : rows) {
    FeatureRow featureRow;

    // Walk the topological order (§5.10); fall back to declaration order if the
    // order is absent. A `feature` dependency reads a value already placed in
    // `featureRow` by an earlier node.
    const std::vector<std::string>& order = schema_.executionOrder;
    for (const auto& name : order) {
      const auto found = byName.find(name);
      if (found == byName.end()) continue;
      const auto& feature = *found->second;

      std::vector<double> inputs;
      bool missing = false;
      for (const auto& ref : featureRefs(feature)) {
        const auto dependency = resolveDependency(ref, row, featureRow, feature.name);
        if (!dependency) {
          missing = true;
          break;
        }
        inputs.push_back(*dependency);
      }

      // §5.8 order: operator -> first MissingSpec fill -> transform pipeline ->
      // one more MissingSpec pass for transform-produced missing -> binding.
      std::optional<double> value;
      if (!missing) value = computeOperator(feature, inputs);
      if (!value) value = fillFromSpec(feature);
      if (!value) continue;

      for (const auto& transform : feature.transform) {
        auto next = applyTransform(transform, *value);
        if (!next) {
          value = fillFromSpec(feature);  // second pass, same MissingSpec
          break;
        }
        value = next;
      }
      if (!value) continue;
      if (!std::isfinite(*value)) {
        reject(TabularErrorCode::NonFiniteValue,
               "feature \"" + feature.name + "\" produced a non-finite value");
      }
      featureRow[feature.name] = *value;
    }

    for (const auto& feature : schema_.categorical) {
      const auto vocab = vocabs_.find(feature.name);
      if (vocab == vocabs_.end()) {
        reject(TabularErrorCode::FeatureInvalid,
               "categorical feature \"" + feature.name + "\" has no loaded vocabulary");
      }
      CellValue cell = std::monostate{};
      if (const auto it = row.find(feature.source); it != row.end()) cell = it->second;
      const int id = vocab->second.lookup(cell, feature.unknownId, feature.missingId);
      // The FeatureRow key is the feature name only; the raw source column is a
      // read-only input cell and must not be written back as an output key.
      featureRow[feature.name] = static_cast<double>(id);
    }
    out.push_back(std::move(featureRow));
  }
  return out;
}

}  // namespace nitro::onnx::tabular::engine
