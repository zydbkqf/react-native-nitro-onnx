#include "engine/feature_engine.hpp"

#include <algorithm>
#include <cmath>
#include <optional>
#include <utility>

#include "TabularErrors.hpp"
#include "engine/calendar.hpp"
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

// Resolves the raw date cell for a time_component feature. A `feature` reference
// to a date node is not supported in this slice; the date column is read raw.
bool resolveDateCell(const schema::ContinuousFeature& feature, const RawRow& row, CellValue& out) {
  const auto refs = featureRefs(feature);
  const auto& ref = refs[0];
  if (ref.kind == schema::RefKind::Feature) {
    reject(TabularErrorCode::FeatureDependencyUnsupported,
           "feature \"" + feature.name + "\" time_component cannot reference a feature");
  }
  const auto it = row.find(ref.name);
  if (it == row.end()) return false;
  out = it->second;
  return true;
}

double dateComponentValue(const schema::TimeComponent& comp, const CalendarDate& date,
                          const std::optional<std::string>& baseDate) {
  switch (comp) {
    case schema::TimeComponent::Year: return date.year;
    case schema::TimeComponent::Month: return date.month;
    case schema::TimeComponent::Quarter: return (date.month - 1) / 3 + 1;
    case schema::TimeComponent::Week: return date.isoWeek;
    case schema::TimeComponent::Weekday: return date.weekday;
    case schema::TimeComponent::DayOfMonth: return date.day;
    case schema::TimeComponent::DayOfYear: return date.dayOfYear;
    case schema::TimeComponent::DaysSince: {
      CalendarDate base;
      if (!parseCalendarCell(CellValue(*baseDate), true, base)) {
        reject(TabularErrorCode::InvalidTime, "baseDate is not a valid ISO date");
      }
      return static_cast<double>(civilOrdinal(date.year, date.month, date.day) -
                                 civilOrdinal(base.year, base.month, base.day));
    }
  }
  return 0.0;
}

// Stable serialization of a grouping key cell. Missing/blank → nullopt.
std::optional<std::string> groupKeyCell(const CellValue& cell) {
  if (std::holds_alternative<std::monostate>(cell)) return std::nullopt;
  if (const auto* text = std::get_if<std::string>(&cell)) {
    if (isBlankString(*text)) return std::nullopt;
    return "s:" + *text;
  }
  if (const auto* number = std::get_if<double>(&cell)) return "d:" + std::to_string(*number);
  if (const auto* flag = std::get_if<bool>(&cell)) return "b:" + std::to_string(*flag);
  return std::nullopt;
}

std::optional<std::string> groupKey(const schema::GroupingSpec& grouping, const RawRow& row) {
  if (!grouping.groupBy || grouping.groupBy->empty()) return std::string{};
  std::string key;
  for (const auto& column : *grouping.groupBy) {
    const auto it = row.find(column);
    if (it == row.end()) return std::nullopt;
    const auto part = groupKeyCell(it->second);
    if (!part) return std::nullopt;
    key += *part + '\x1f';
  }
  return key;
}

std::optional<double> aggregateShare(schema::ShareAggregate aggregate,
                                     const std::vector<double>& values) {
  if (values.empty()) return std::nullopt;
  switch (aggregate) {
    case schema::ShareAggregate::Sum: {
      double sum = 0.0;
      for (const double v : values) sum += v;
      return sum;
    }
    case schema::ShareAggregate::Mean: {
      double sum = 0.0;
      for (const double v : values) sum += v;
      return sum / static_cast<double>(values.size());
    }
    case schema::ShareAggregate::Max:
      return *std::max_element(values.begin(), values.end());
    case schema::ShareAggregate::Min:
      return *std::min_element(values.begin(), values.end());
  }
  return std::nullopt;
}

std::optional<double> shareNumerator(const schema::ContinuousFeature& feature, const RawRow& row,
                                     const FeatureRow& featureRow) {
  const auto refs = featureRefs(feature);
  return resolveDependency(refs[0], row, featureRow, feature.name);
}

// Batch-scope share pass: group this batch by `groupBy`, aggregate the numerator
// into the per-group denominator, then write `x / denominator` per row (§6.3).
// Missing group keys and empty groups route through the feature MissingSpec.
void applyShareFeatures(const schema::TabularSchema& schema, const std::vector<RawRow>& rows,
                        std::vector<FeatureRow>& featureRows) {
  for (const auto& feature : schema.continuous) {
    if (feature.op != "share") continue;
    const auto& grouping = *feature.grouping;
    const auto& policy = feature.denominator.value_or(schema::DenominatorPolicy{});
    const bool rejectMissingKey = grouping.missingGroupPolicy == "reject";

    std::unordered_map<std::string, std::vector<double>> groupValues;
    std::vector<std::optional<std::string>> rowKey(rows.size());
    std::vector<bool> rowMissing(rows.size(), false);

    for (size_t i = 0; i < rows.size(); ++i) {
      const auto key = groupKey(grouping, rows[i]);
      if (!key) {
        if (rejectMissingKey) {
          reject(TabularErrorCode::FeatureInvalid,
                 "share feature \"" + feature.name + "\" has a missing group key (reject policy)");
        }
        rowMissing[i] = true;
        continue;
      }
      rowKey[i] = *key;
      const auto numerator = shareNumerator(feature, rows[i], featureRows[i]);
      if (numerator && std::isfinite(*numerator)) groupValues[*key].push_back(*numerator);
    }

    std::unordered_map<std::string, double> denominator;
    for (const auto& [key, values] : groupValues) {
      if (const auto agg = aggregateShare(*feature.denominatorAggregate, values)) {
        denominator[key] = *agg;
      }
    }

    for (size_t i = 0; i < rows.size(); ++i) {
      std::optional<double> value;
      if (!rowMissing[i]) {
        const auto numerator = shareNumerator(feature, rows[i], featureRows[i]);
        const auto denomIt = rowKey[i] ? denominator.find(*rowKey[i]) : denominator.end();
        if (numerator && denomIt != denominator.end()) {
          const double denom = denomIt->second;
          if (denom == 0.0) {
            if (policy.zero == schema::DenomZero::Reject) {
              reject(TabularErrorCode::FeatureInvalid,
                     "share feature \"" + feature.name + "\" has a zero divisor (reject policy)");
            }
          } else if (denom < 0.0 && policy.negative == schema::DenomNegative::Reject) {
            reject(TabularErrorCode::FeatureInvalid,
                   "share feature \"" + feature.name + "\" has a negative divisor (reject policy)");
          } else {
            value = *numerator / denom;
          }
        }
      }
      if (!value) value = fillFromSpec(feature);
      if (!value) continue;
      if (!std::isfinite(*value)) {
        reject(TabularErrorCode::NonFiniteValue,
               "share feature \"" + feature.name + "\" produced a non-finite value");
      }
      featureRows[i][feature.name] = *value;
    }
  }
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

      // share is a batch-level aggregate; it is resolved in a separate pass
      // after every single-row feature for the batch has been computed.
      if (feature.op == "share") continue;

      std::optional<double> value;
      if (feature.op == "time_component") {
        CellValue dateCell = std::monostate{};
        if (resolveDateCell(feature, row, dateCell)) {
          CalendarDate date;
          if (parseCalendarCell(dateCell, true, date)) {
            value = dateComponentValue(*feature.timeComponent, date, feature.baseDate);
          }
        }
      } else {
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
        if (!missing) value = computeOperator(feature, inputs);
      }

      // §5.8 order: operator -> first MissingSpec fill -> transform pipeline ->
      // one more MissingSpec pass for transform-produced missing -> binding.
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

  // Batch-scope share aggregates run over the resolved batch after every
  // single-row feature and categorical encoding are in place.
  applyShareFeatures(schema_, rows, out);
  return out;
}

}  // namespace nitro::onnx::tabular::engine
