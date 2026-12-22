#include "engine/feature_engine.hpp"

#include <algorithm>
#include <cmath>
#include <deque>
#include <limits>
#include <optional>
#include <unordered_map>
#include <unordered_set>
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

// RowKey value for one row; a missing / blank cell is not a de-duplicated key.
std::optional<std::string> rowKeyValue(const RawRow& row, const std::string& column) {
  const auto it = row.find(column);
  if (it == row.end()) return std::nullopt;
  return groupKeyCell(it->second);
}

// §6.7 rowKey repeat validation: duplicates inside `history` and duplicates
// between `history` and `rows` are rejected; repeats inside `rows` are allowed.
// Without a configured rowKey this check is skipped entirely.
void validateRowKeys(const std::vector<RawRow>& history, const std::vector<RawRow>& rows,
                     const std::string& rowKeyColumn) {
  std::unordered_set<std::string> seen;
  for (size_t i = 0; i < history.size(); ++i) {
    const auto key = rowKeyValue(history[i], rowKeyColumn);
    if (!key) continue;
    if (!seen.insert(*key).second) {
      reject(TabularErrorCode::DuplicateRowKey,
             "duplicate rowKey in history; rowIndex=" + std::to_string(i) + " source=history");
    }
  }
  for (size_t i = 0; i < rows.size(); ++i) {
    const auto key = rowKeyValue(rows[i], rowKeyColumn);
    if (!key) continue;
    if (seen.count(*key)) {
      reject(TabularErrorCode::DuplicateRowKey,
             "rowKey duplicated between history and rows; rowIndex=" + std::to_string(i) +
                 " source=rows");
    }
  }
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

// Accumulates finite, non-missing samples for a rolling window.
struct WindowAgg {
  int n = 0;
  double sum = 0.0;
  double min = std::numeric_limits<double>::infinity();
  double max = -std::numeric_limits<double>::infinity();
};

void addWindowSample(WindowAgg& agg, double v) {
  ++agg.n;
  agg.sum += v;
  agg.min = std::min(agg.min, v);
  agg.max = std::max(agg.max, v);
}

// Stable variance (§11.2): Σ(x − mean)² over the window samples, never the
// E[X²] − E[X]² identity that loses precision to cancellation.
double stableVariance(const std::vector<double>& samples, schema::VarianceMode mode) {
  const int n = static_cast<int>(samples.size());
  double mean = 0.0;
  for (double x : samples) mean += x;
  mean /= static_cast<double>(n);
  double ss = 0.0;
  for (double x : samples) {
    const double d = x - mean;
    ss += d * d;
  }
  const double denom = mode == schema::VarianceMode::Sample ? static_cast<double>(n - 1)
                                                            : static_cast<double>(n);
  return ss / denom;
}

double rollingAggregate(const schema::ContinuousFeature& feature, const WindowAgg& agg,
                        const std::vector<double>& samples) {
  if (feature.op == "rolling_mean") return agg.sum / static_cast<double>(agg.n);
  if (feature.op == "rolling_min") return agg.min;
  if (feature.op == "rolling_max") return agg.max;
  double variance = stableVariance(samples, *feature.varianceMode);
  variance = std::max(variance, 0.0);
  return feature.op == "rolling_variance" ? variance : std::sqrt(variance);
}

struct WindowSample { size_t pos; double value; };

// Welford accumulator carried on each stack entry: count/mean/M2 over the
// entries from the stack bottom up to this one.
struct WelfordEntry {
  double value;
  int count;
  double mean;
  double m2;
};

struct WelfordStack {
  std::deque<WelfordEntry> items;

  void push(double v) {
    if (items.empty()) {
      items.push_back({v, 1, v, 0.0});
    } else {
      const WelfordEntry& t = items.back();
      const int n = t.count + 1;
      const double mean = t.mean + (v - t.mean) / n;
      const double m2 = t.m2 + (v - t.mean) * (v - mean);
      items.push_back({v, n, mean, m2});
    }
  }
  void pop() { items.pop_back(); }
  bool empty() const { return items.empty(); }
  const WelfordEntry& top() const { return items.back(); }
};

struct WindowStats { int count; double mean; double m2; };

// Combine two Welford groups (Chan et al. parallel merge): M2 keeps the stable
// sum of squared deviations, never the E[X²] − E[X]² identity.
WindowStats mergeStats(const WelfordStack& a, const WelfordStack& b) {
  if (a.empty()) {
    if (b.empty()) return {0, 0.0, 0.0};
    return {b.top().count, b.top().mean, b.top().m2};
  }
  if (b.empty()) return {a.top().count, a.top().mean, a.top().m2};
  const WelfordEntry& A = a.top();
  const WelfordEntry& B = b.top();
  const int n = A.count + B.count;
  const double delta = B.mean - A.mean;
  const double mean = A.mean + delta * B.count / n;
  const double m2 = A.m2 + B.m2 + delta * delta * A.count * B.count / n;
  return {n, mean, m2};
}

// Sliding window: two-stack Welford queue gives O(1)-amortized count/mean/M2;
// monotonic deques give min/max (§11.2). Samples leave through evict(); when the
// out stack is empty the in stack is drained into it, preserving FIFO order.
struct SlidingWindow {
  std::deque<WindowSample> order;
  std::deque<WindowSample> minQ;
  std::deque<WindowSample> maxQ;
  WelfordStack inStack;
  WelfordStack outStack;

  void push(size_t pos, double v) {
    order.push_back({pos, v});
    inStack.push(v);
    while (!minQ.empty() && minQ.back().value >= v) minQ.pop_back();
    minQ.push_back({pos, v});
    while (!maxQ.empty() && maxQ.back().value <= v) maxQ.pop_back();
    maxQ.push_back({pos, v});
  }

  void evictOne() {
    if (outStack.empty()) {
      while (!inStack.empty()) {
        const double v = inStack.top().value;
        inStack.pop();
        outStack.push(v);
      }
    }
    outStack.pop();
  }

  void evict(size_t lo) {
    while (!order.empty() && order.front().pos < lo) {
      const WindowSample s = order.front();
      order.pop_front();
      evictOne();
      if (!minQ.empty() && minQ.front().pos == s.pos) minQ.pop_front();
      if (!maxQ.empty() && maxQ.front().pos == s.pos) maxQ.pop_front();
    }
  }

  WindowStats stats() const { return mergeStats(inStack, outStack); }
  int count() const { return stats().count; }
  double mean() const { return stats().mean; }
  double min() const { return minQ.front().value; }
  double max() const { return maxQ.front().value; }

  double variance(schema::VarianceMode mode) const {
    const WindowStats st = stats();
    if (st.count < 2) return 0.0;
    const double denom = mode == schema::VarianceMode::Sample
                             ? static_cast<double>(st.count - 1)
                             : static_cast<double>(st.count);
    return st.m2 / denom;
  }
};

double slidingAggregate(const schema::ContinuousFeature& feature, const SlidingWindow& win) {
  if (feature.op == "rolling_mean") return win.mean();
  if (feature.op == "rolling_min") return win.min();
  if (feature.op == "rolling_max") return win.max();
  double variance = std::max(win.variance(*feature.varianceMode), 0.0);
  return feature.op == "rolling_variance" ? variance : std::sqrt(variance);
}

// OLS slope over (group-order index, value) pairs using centered sums (§11.2):
// slope = cov(x,y) / var(x), avoiding the n·Σx² − (Σx)² cancellation form.
std::optional<double> indexSlope(const std::vector<std::pair<int, double>>& pts) {
  const int n = static_cast<int>(pts.size());
  if (n < 2) return std::nullopt;
  double meanX = 0.0, meanY = 0.0;
  for (const auto& [x, y] : pts) {
    meanX += static_cast<double>(x);
    meanY += y;
  }
  meanX /= static_cast<double>(n);
  meanY /= static_cast<double>(n);
  double cov = 0.0, varX = 0.0;
  for (const auto& [x, y] : pts) {
    const double dx = static_cast<double>(x) - meanX;
    const double dy = y - meanY;
    cov += dx * dy;
    varX += dx * dx;
  }
  if (varX == 0.0) return std::nullopt;
  return cov / varX;
}

// Rolling / cumsum / trend_slope batch pass. Windows are ordered by the raw
// input order for pure-rows windows (§6.4.2); period alignment and history
// context arrive with the period slice.
void applyWindowFeatures(const schema::TabularSchema& schema, const std::vector<RawRow>& rows,
                         std::vector<FeatureRow>& featureRows) {
  for (const auto& feature : schema.continuous) {
    const bool rolling = feature.op.rfind("rolling_", 0) == 0;
    const bool cumsum = feature.op == "cumsum";
    const bool trend = feature.op == "trend_slope";
    if (!rolling && !cumsum && !trend) continue;

    const auto& grouping = *feature.grouping;
    const bool rejectMissingKey = grouping.missingGroupPolicy == "reject";

    std::vector<std::optional<double>> source(rows.size());
    std::vector<bool> rowMissing(rows.size(), false);
    std::unordered_map<std::string, std::vector<size_t>> groups;

    for (size_t i = 0; i < rows.size(); ++i) {
      const auto key = groupKey(grouping, rows[i]);
      if (!key) {
        if (rejectMissingKey) {
          reject(TabularErrorCode::FeatureInvalid,
                 "window feature \"" + feature.name + "\" has a missing group key (reject policy)");
        }
        rowMissing[i] = true;
        continue;
      }
      const auto dep = featureRefs(feature)[0];
      source[i] = resolveDependency(dep, rows[i], featureRows[i], feature.name);
      if (source[i] && !std::isfinite(*source[i])) source[i] = std::nullopt;
      groups[*key].push_back(i);
    }

    for (auto& [key, indices] : groups) {
      if (cumsum) {
        double running = 0.0;
        bool hasRunning = false;
        for (size_t k = 0; k < indices.size(); ++k) {
          const size_t i = indices[k];
          std::optional<double> value;
          if (source[i]) {
            running += *source[i];
            hasRunning = true;
          }
          if (!feature.includeCurrent) {
            // Exclude the current row: output the running sum before it.
            if (hasRunning) value = running - (source[i].value_or(0.0));
          } else if (source[i]) {
            value = running;
          } else if (feature.missingBehavior == schema::MissingBehavior::SkipContinue) {
            if (hasRunning) value = running;
          } else {
            value = std::nullopt;  // propagate_missing: current row routes to missing
          }
          if (!value) value = fillFromSpec(feature);
          if (!value) continue;
          if (!std::isfinite(*value)) {
            reject(TabularErrorCode::NonFiniteValue,
                   "cumsum feature \"" + feature.name + "\" produced a non-finite value");
          }
          featureRows[i][feature.name] = *value;
        }
        continue;
      }

      const size_t size = static_cast<size_t>(feature.window->size);
      const int minPeriods = feature.window->minPeriods;
      const bool incremental = feature.window->includeCurrent && !trend;
      SlidingWindow win;
      for (size_t k = 0; k < indices.size(); ++k) {
        const size_t i = indices[k];
        const size_t lo = k >= size ? k - size + 1 : 0;

        std::optional<double> value;
        if (incremental) {
          win.evict(lo);
          if (source[i]) win.push(k, *source[i]);
          if (win.count() >= minPeriods) value = slidingAggregate(feature, win);
        } else {
          WindowAgg agg;
          std::vector<std::pair<int, double>> pts;
          std::vector<double> samples;
          for (size_t j = lo; j <= k; ++j) {
            const size_t gi = indices[j];
            if (!feature.window->includeCurrent && gi == indices[k]) continue;
            if (source[gi]) {
              addWindowSample(agg, *source[gi]);
              pts.push_back({static_cast<int>(j), *source[gi]});
              samples.push_back(*source[gi]);
            }
          }
          if (trend) {
            if (pts.size() >= 2) value = indexSlope(pts);
          } else {
            if (agg.n >= minPeriods) value = rollingAggregate(feature, agg, samples);
          }
        }

        if (!value) {
          if (feature.window->insufficient == schema::InsufficientPolicy::Reject) {
            reject(TabularErrorCode::WindowSpecInvalid,
                   "window feature \"" + feature.name + "\" has fewer than minPeriods samples");
          }
          value = fillFromSpec(feature);
        }
        if (!value) continue;
        if (!std::isfinite(*value)) {
          reject(TabularErrorCode::NonFiniteValue,
                 "window feature \"" + feature.name + "\" produced a non-finite value");
        }
        featureRows[i][feature.name] = *value;
      }
    }
  }
}

// Resolves the schema time column for one row. Missing cell → nullopt; an
// unresolvable cell throws InvalidTime (same contract as time_component).
std::optional<CalendarDate> rowDate(const schema::TabularSchema& schema, const RawRow& row) {
  if (!schema.timeColumn) return std::nullopt;
  const auto it = row.find(*schema.timeColumn);
  if (it == row.end()) return std::nullopt;
  CalendarDate date;
  if (!parseCalendarCell(it->second, true, date)) return std::nullopt;
  return date;
}

// Whether `cand` falls in the period immediately before `target` (§6.9
// calendar_period): yoy matches the prior calendar year, mom the prior
// calendar month (wrapping across year boundaries).
bool priorPeriod(const CalendarDate& target, const CalendarDate& cand, schema::PeriodKind kind) {
  if (kind == schema::PeriodKind::Year) return cand.year == target.year - 1;
  return cand.year * 12 + cand.month == target.year * 12 + target.month - 1;
}

std::optional<double> periodAggregate(schema::PeriodAggregate aggregate, const std::vector<double>& v) {
  if (v.empty()) return std::nullopt;
  switch (aggregate) {
    case schema::PeriodAggregate::Sum: {
      double sum = 0.0;
      for (double x : v) sum += x;
      return sum;
    }
    case schema::PeriodAggregate::Mean: {
      double sum = 0.0;
      for (double x : v) sum += x;
      return sum / static_cast<double>(v.size());
    }
    case schema::PeriodAggregate::Max:
      return *std::max_element(v.begin(), v.end());
    case schema::PeriodAggregate::Min:
      return *std::min_element(v.begin(), v.end());
  }
  return std::nullopt;
}

// yoy / mom batch pass: match same-group records from the prior period,
// aggregate them as the reference, and compute (current - reference) /
// reference (§6.9). History context is not consumed in this slice.
void applyPeriodFeatures(const schema::TabularSchema& schema, const std::vector<RawRow>& rows,
                         std::vector<FeatureRow>& featureRows) {
  for (const auto& feature : schema.continuous) {
    if (feature.op != "yoy" && feature.op != "mom") continue;

    const auto& match = *feature.match;
    const auto& grouping = match.grouping;
    const bool rejectMissingKey = grouping.missingGroupPolicy == "reject";
    const auto& policy = feature.denominator.value_or(schema::DenominatorPolicy{});

    std::vector<std::optional<std::string>> key(rows.size());
    std::vector<std::optional<CalendarDate>> date(rows.size());
    std::vector<std::optional<double>> source(rows.size());
    std::vector<bool> rowMissing(rows.size(), false);

    for (size_t i = 0; i < rows.size(); ++i) {
      const auto group = groupKey(grouping, rows[i]);
      if (!group) {
        if (rejectMissingKey) {
          reject(TabularErrorCode::FeatureInvalid,
                 "period feature \"" + feature.name + "\" has a missing group key (reject policy)");
        }
        rowMissing[i] = true;
        continue;
      }
      key[i] = *group;
      date[i] = rowDate(schema, rows[i]);
      if (!date[i]) {
        rowMissing[i] = true;
        continue;
      }
      const auto dep = featureRefs(feature)[0];
      source[i] = resolveDependency(dep, rows[i], featureRows[i], feature.name);
      if (source[i] && !std::isfinite(*source[i])) source[i] = std::nullopt;
    }

    for (size_t i = 0; i < rows.size(); ++i) {
      if (rowMissing[i]) continue;
      std::optional<double> value;
      if (source[i]) {
        std::vector<double> candidates;
        for (size_t j = 0; j < rows.size(); ++j) {
          if (j == i || rowMissing[j] || !key[j] || !date[j] || !source[j]) continue;
          if (*key[j] != *key[i]) continue;
          if (priorPeriod(*date[i], *date[j], *feature.period)) candidates.push_back(*source[j]);
        }
        if (match.onMultiple == "reject" && candidates.size() > 1) {
          reject(TabularErrorCode::MatchMultipleCandidates,
                 "period feature \"" + feature.name + "\" matched multiple same-period candidates");
        }
        const auto reference = periodAggregate(match.aggregate, candidates);
        if (!reference) {
          if (feature.missingPeriod == schema::MissingPeriod::Reject) {
            reject(TabularErrorCode::FeatureInvalid,
                   "period feature \"" + feature.name + "\" has no reference for the period");
          }
          value = std::nullopt;
        } else {
          if (*reference == 0.0) {
            if (policy.zero == schema::DenomZero::Reject) {
              reject(TabularErrorCode::FeatureInvalid,
                     "period feature \"" + feature.name + "\" has a zero reference (reject policy)");
            }
          } else if (*reference < 0.0 && policy.negative == schema::DenomNegative::Reject) {
            reject(TabularErrorCode::FeatureInvalid,
                   "period feature \"" + feature.name + "\" has a negative reference (reject policy)");
          } else {
            value = (*source[i] - *reference) / *reference;
          }
        }
      }
      if (!value) value = fillFromSpec(feature);
      if (!value) continue;
      if (!std::isfinite(*value)) {
        reject(TabularErrorCode::NonFiniteValue,
               "period feature \"" + feature.name + "\" produced a non-finite value");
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

std::vector<FeatureRow> FeatureEngine::compute(const std::vector<RawRow>& rows,
                                               const std::vector<RawRow>* history) const {
  std::unordered_map<std::string, const schema::ContinuousFeature*> byName;
  for (const auto& feature : schema_.continuous) byName.emplace(feature.name, &feature);

  const std::vector<RawRow> emptyHistory;
  const std::vector<RawRow>& hist = history ? *history : emptyHistory;
  if (schema_.rowKey) validateRowKeys(hist, rows, *schema_.rowKey);

  // §6.4.2: history rows precede rows in the combined candidate sequence; the
  // returned FeatureRow map covers rows only.
  std::vector<RawRow> combined;
  combined.reserve(hist.size() + rows.size());
  combined.insert(combined.end(), hist.begin(), hist.end());
  combined.insert(combined.end(), rows.begin(), rows.end());

  std::vector<FeatureRow> out;
  out.reserve(combined.size());
  for (const auto& row : combined) {
    FeatureRow featureRow;

    // Walk the topological order (§5.10); fall back to declaration order if the
    // order is absent. A `feature` dependency reads a value already placed in
    // `featureRow` by an earlier node.
    const std::vector<std::string>& order = schema_.executionOrder;
    for (const auto& name : order) {
      const auto found = byName.find(name);
      if (found == byName.end()) continue;
      const auto& feature = *found->second;

      // share and window/cumsum/trend operators are batch-level aggregates;
      // they are resolved in a separate pass after every single-row feature
      // for the batch has been computed.
      const bool batchLevel = feature.op == "share" || feature.op.rfind("rolling_", 0) == 0 ||
                              feature.op == "cumsum" || feature.op == "trend_slope" ||
                              feature.op == "yoy" || feature.op == "mom";
      if (batchLevel) continue;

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

  // Batch-scope share aggregates run over the resolved combined sequence after
  // every single-row feature and categorical encoding are in place.
  applyShareFeatures(schema_, combined, out);
  // Rolling / cumsum / trend_slope windows run after share so a numerator may
  // read an earlier computed node in the DAG.
  applyWindowFeatures(schema_, combined, out);
  // yoy / mom period matching runs after the window pass.
  applyPeriodFeatures(schema_, combined, out);

  // Feature rows for the trailing `rows` segment only (§6.7); history rows are
  // context and are not returned.
  std::vector<FeatureRow> result;
  result.reserve(rows.size());
  for (size_t i = hist.size(); i < combined.size(); ++i) {
    result.push_back(std::move(out[i]));
  }
  return result;
}

}  // namespace nitro::onnx::tabular::engine
