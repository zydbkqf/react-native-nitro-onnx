#include "engine/feature_engine.hpp"

#include <cmath>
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

// Feature-level fill (§5.9): an operator that produced a missing value is
// filled here from the declared MissingSpec. Without a spec the feature stays
// absent and the binder rejects the row at binding time.
void fillMissing(const schema::ContinuousFeature& feature, FeatureRow& out) {
  if (!feature.missing) return;
  const auto& spec = *feature.missing;
  const double value = spec.kind == schema::MissingKind::Fixed ? spec.value : spec.trainingMean;
  if (!std::isfinite(value)) {
    reject(TabularErrorCode::NonFiniteValue,
           "feature \"" + feature.name + "\" missing fill value is not finite");
  }
  out[feature.name] = value;
}

void emitValue(const schema::ContinuousFeature& feature, double value, FeatureRow& out) {
  if (!std::isfinite(value)) {
    reject(TabularErrorCode::NonFiniteValue,
           "feature \"" + feature.name + "\" produced a non-finite value");
  }
  out[feature.name] = value;
}

}  // namespace

FeatureEngine::FeatureEngine(const schema::TabularSchema& schema) : schema_(schema) {}

std::vector<FeatureRow> FeatureEngine::compute(const std::vector<RawRow>& rows) const {
  std::vector<FeatureRow> out;
  out.reserve(rows.size());
  for (const auto& row : rows) {
    FeatureRow featureRow;
    for (const auto& feature : schema_.continuous) {
      const auto& source = feature.source;
      if (feature.op == "raw") {
        double value = 0.0;
        if (!resolveSource(row, feature.name, source[0], value)) {
          fillMissing(feature, featureRow);
          continue;
        }
        emitValue(feature, value, featureRow);
      } else if (feature.op == "difference") {
        double left = 0.0;
        double right = 0.0;
        if (!resolveSource(row, feature.name, source[0], left) ||
            !resolveSource(row, feature.name, source[1], right)) {
          fillMissing(feature, featureRow);
          continue;
        }
        emitValue(feature, left - right, featureRow);
      } else if (feature.op == "ratio" || feature.op == "unit_price") {
        double numerator = 0.0;
        double divisor = 0.0;
        if (!resolveSource(row, feature.name, source[0], numerator) ||
            !resolveSource(row, feature.name, source[1], divisor)) {
          fillMissing(feature, featureRow);
          continue;
        }
        const auto& policy =
            feature.denominator.value_or(schema::DenominatorPolicy{});
        if (divisor == 0.0) {
          if (policy.zero == schema::DenomZero::Missing) {
            fillMissing(feature, featureRow);
            continue;
          }
          reject(TabularErrorCode::FeatureInvalid,
                 "feature \"" + feature.name + "\" has a zero divisor (reject policy)");
        }
        if (divisor < 0.0 && policy.negative == schema::DenomNegative::Reject) {
          reject(TabularErrorCode::FeatureInvalid,
                 "feature \"" + feature.name + "\" has a negative divisor (reject policy)");
        }
        emitValue(feature, numerator / divisor, featureRow);
      } else {
        reject(TabularErrorCode::TransformInvalid,
               "operator \"" + feature.op + "\" is not implemented in this slice");
      }
    }
    out.push_back(std::move(featureRow));
  }
  return out;
}

}  // namespace nitro::onnx::tabular::engine
