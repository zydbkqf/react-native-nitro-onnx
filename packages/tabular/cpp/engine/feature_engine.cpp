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

// Computes the operator result for one row. std::nullopt means the operator
// produced a missing value; a reject-policy violation throws.
std::optional<double> computeOperator(const schema::ContinuousFeature& feature, const RawRow& row) {
  const auto& source = feature.source;

  if (feature.op == "raw") {
    double value = 0.0;
    if (!resolveSource(row, feature.name, source[0], value)) return std::nullopt;
    return value;
  }

  if (feature.op == "difference") {
    double left = 0.0;
    double right = 0.0;
    if (!resolveSource(row, feature.name, source[0], left) ||
        !resolveSource(row, feature.name, source[1], right)) {
      return std::nullopt;
    }
    return left - right;
  }

  if (feature.op == "ratio" || feature.op == "unit_price") {
    double numerator = 0.0;
    double divisor = 0.0;
    if (!resolveSource(row, feature.name, source[0], numerator) ||
        !resolveSource(row, feature.name, source[1], divisor)) {
      return std::nullopt;
    }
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
  std::vector<FeatureRow> out;
  out.reserve(rows.size());
  for (const auto& row : rows) {
    FeatureRow featureRow;
    for (const auto& feature : schema_.continuous) {
      // §5.8 order: operator -> first MissingSpec fill -> transform pipeline ->
      // one more MissingSpec pass for transform-produced missing -> binding.
      auto value = computeOperator(feature, row);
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
