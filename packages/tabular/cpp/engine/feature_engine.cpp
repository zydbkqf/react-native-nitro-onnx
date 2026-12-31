#include "engine/feature_engine.hpp"

#include <algorithm>
#include <cmath>
#include <deque>
#include <limits>
#include <numeric>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "TabularErrors.hpp"
#include "engine/batch_limit.hpp"
#include "engine/calendar.hpp"
#include "engine/cell.hpp"
#include "engine/streaming_policy.hpp"

namespace nitro::onnx::tabular::engine {

namespace {

[[noreturn]] void reject(TabularErrorCode code, const std::string& message, ErrorContext context = {}) {
  throw TabularException(code, message, std::move(context));
}

// Resolves an existing group slot or guards a new one against the streaming
// session entry ceiling. Reused slots are not counted; reaching the cap fails
// closed (BatchTooLarge) instead of evicting an old group.
template <typename State>
State& streamGroupSlot(std::unordered_map<std::string, State>& groups,
                       const std::string& key, StreamState& state,
                       const BatchLimits& limits, ErrorContext context) {
  auto existing = groups.find(key);
  if (existing != groups.end()) {
    return existing->second;
  }
  if (!streamEntryWithinLimit(state.entryCount, limits)) {
    reject(TabularErrorCode::BatchTooLarge,
           "streaming grouping cardinality exceeds the entry limit of " +
               std::to_string(limits.maxStreamGroupEntries),
           std::move(context));
  }
  ++state.entryCount;
  return groups.emplace(key, State{}).first->second;
}

// Maps a combined (history+rows) row index to structured envelope context:
// history rows carry no original rows index; rows rows carry their trailing index.
ErrorContext rowContext(size_t combinedIdx, size_t historySize, const std::string& feature) {
  ErrorContext ctx;
  ctx.feature = feature;
  if (combinedIdx < historySize) {
    ctx.source = RowSource::History;
  } else {
    ctx.source = RowSource::Rows;
    ctx.rowIndex = combinedIdx - historySize;
  }
  return ctx;
}

// Default UTC provider for host / headless construction without a configured
// calendar timezone. A package whose schema names a timezone resolves it in the
// platform loader; an unsupported id raises TIMEZONE_UNSUPPORTED there instead
// of reaching this fallback.
const UtcTimezoneProvider& defaultUtcProvider() {
  static const UtcTimezoneProvider inst;
  return inst;
}

// §6.4.2 ordering helpers (defined below): row date resolution, secondary-cell
// comparison, feature-level stable order, and the time-ordered classification.
std::optional<CalendarDate> rowDate(const schema::TabularSchema&, const RawTable&,
                                    std::size_t, const ITimezoneProvider&, ErrorContext);
int compareSortCell(const CellValue&, const CellValue&);
std::vector<size_t> featureOrder(const schema::TabularSchema&, const RawTable&,
                                 bool, const ITimezoneProvider&, size_t);
bool featureTimeOrdered(const schema::ContinuousFeature&);
long long durationLeftOrdinal(const CalendarDate&, double, const std::string&);
bool withinDuration(long long, long long, long long, const std::string&);
long long cumsumPeriodKey(const CalendarDate&, schema::ResetPeriod,
                          const schema::CalendarSpec*);

// Resolves one source cell for a numeric feature. Returns true with `out` set
// when present; false when the cell is missing; throws on a type mismatch.
bool resolveSource(const RawTable& table, std::size_t row, const std::string& feature,
                   const std::string& source, double& out, ErrorContext context = {}) {
  const CellValue* cell = table.find(row, source);
  if (!cell) return false;
  double parsed = 0.0;
  const auto result = parseNumericCell(*cell, parsed);
  if (result == CellParseResult::Ok) {
    out = parsed;
    return true;
  }
  if (result == CellParseResult::Missing) return false;
  reject(TabularErrorCode::SchemaTypeMismatch,
         "feature \"" + feature + "\" source \"" + source + "\" has a non-numeric value",
         std::move(context));
}

// Feature-level fill (§5.9): applied once after the operator produced a missing
// value, and again after a transform produced a missing value. Without a spec the
// feature stays absent and the binder rejects the row at binding time.
std::optional<double> fillFromSpec(const schema::ContinuousFeature& feature, ErrorContext context = {}) {
  if (!feature.missing) return std::nullopt;
  const auto& spec = *feature.missing;
  const double value = spec.kind == schema::MissingKind::Fixed ? spec.value : spec.trainingMean;
  if (!std::isfinite(value)) {
    reject(TabularErrorCode::NonFiniteValue,
           "feature \"" + feature.name + "\" missing fill value is not finite",
           std::move(context));
  }
  return value;
}

// Applies one ordered transform entry. Returns the transformed value, or
// std::nullopt when the transform produced a missing value (log1p onInvalid:
// missing); a reject-policy violation throws FeatureInvalid.
std::optional<double> applyTransform(const schema::TransformSpec& transform, double value,
                                     ErrorContext context = {}) {
  switch (transform.kind) {
    case schema::TransformKind::Log1p:
      if (value <= -1.0) {
        if (transform.onInvalid == schema::InvalidPolicy::Missing) return std::nullopt;
        reject(TabularErrorCode::FeatureInvalid, "log1p domain requires x > -1",
               std::move(context));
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
// a `feature` ref reads an already-computed value in the matrix. Returns
// nullopt when the dependency is absent (missing); throws on a type mismatch.
std::optional<double> resolveDependency(const schema::FeatureRef& ref, const RawTable& table,
                                        std::size_t row, const FeatureMatrix& matrix, size_t rowIdx,
                                        const std::string& featureName, ErrorContext context = {}) {
  if (ref.kind == schema::RefKind::Feature) {
    const double value = matrix.at(rowIdx, ref.name);
    if (std::isnan(value)) return std::nullopt;
    return value;
  }
  double out = 0.0;
  if (!resolveSource(table, row, featureName, ref.name, out, std::move(context))) return std::nullopt;
  return out;
}

// Resolves the raw date cell for a time_component feature. A `feature` reference
// to a date node is not supported in this slice; the date column is read raw.
bool resolveDateCell(const schema::ContinuousFeature& feature, const RawTable& table,
                     std::size_t row, CellValue& out) {
  const auto refs = featureRefs(feature);
  const auto& ref = refs[0];
  if (ref.kind == schema::RefKind::Feature) {
    reject(TabularErrorCode::FeatureDependencyUnsupported,
           "feature \"" + feature.name + "\" time_component cannot reference a feature");
  }
  const CellValue* cell = table.find(row, ref.name);
  if (!cell) return false;
  out = *cell;
  return true;
}

double dateComponentValue(const schema::TimeComponent& comp, const CalendarDate& date,
                          const std::optional<std::string>& baseDate, ErrorContext context = {}) {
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
      static const UtcTimezoneProvider utc;
      if (!parseCalendarCell(CellValue(*baseDate), nullptr, utc, base, context)) {
        reject(TabularErrorCode::InvalidTime, "baseDate is not a valid ISO date",
               std::move(context));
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

std::optional<std::string> groupKey(const schema::GroupingSpec& grouping, const RawTable& table,
                                    std::size_t row) {
  if (!grouping.groupBy || grouping.groupBy->empty()) return std::string{};
  std::string key;
  for (const auto& column : *grouping.groupBy) {
    const CellValue* cell = table.find(row, column);
    if (!cell) return std::nullopt;
    const auto part = groupKeyCell(*cell);
    if (!part) return std::nullopt;
    key += *part + '\x1f';
  }
  return key;
}

// RowKey value for one row; a missing / blank cell is not a de-duplicated key.
std::optional<std::string> rowKeyValue(const RawTable& table, std::size_t row,
                                      const std::string& column) {
  const CellValue* cell = table.find(row, column);
  if (!cell) return std::nullopt;
  return groupKeyCell(*cell);
}

// §6.7 rowKey repeat validation: duplicates inside `history` and duplicates
// between `history` and `rows` are rejected; repeats inside `rows` are allowed.
// Without a configured rowKey this check is skipped entirely.
void validateRowKeys(const RawTable& history, const RawTable& rows,
                     const std::string& rowKeyColumn) {
  std::unordered_set<std::string> seen;
  for (size_t i = 0; i < history.size(); ++i) {
    const auto key = rowKeyValue(history, i, rowKeyColumn);
    if (!key) continue;
    if (!seen.insert(*key).second) {
      ErrorContext ctx;
      ctx.source = RowSource::History;
      reject(TabularErrorCode::DuplicateRowKey,
             "duplicate rowKey in history; rowIndex=" + std::to_string(i) + " source=history",
             std::move(ctx));
    }
  }
  for (size_t i = 0; i < rows.size(); ++i) {
    const auto key = rowKeyValue(rows, i, rowKeyColumn);
    if (!key) continue;
    if (seen.count(*key)) {
      ErrorContext ctx;
      ctx.source = RowSource::Rows;
      ctx.rowIndex = i;
      reject(TabularErrorCode::DuplicateRowKey,
             "rowKey duplicated between history and rows; rowIndex=" + std::to_string(i) +
                 " source=rows",
             std::move(ctx));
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

// Collected denominator participants for one share group / scope slot.
// `hasMissing` tracks a participant whose numerator was absent, separately from
// the finite values passed to the aggregation.
struct ShareSamples {
  std::vector<double> values;
  bool hasMissing = false;
};

// Skip drops missing participants before aggregating; Propagate reports the
// aggregate as missing whenever any participant is missing (§6.6).
std::optional<double> aggregateShareWithPolicy(schema::ShareAggregate aggregate,
                                               schema::AggregateMissing policy,
                                               const ShareSamples& samples) {
  if (policy == schema::AggregateMissing::Propagate && samples.hasMissing) {
    return std::nullopt;
  }
  return aggregateShare(aggregate, samples.values);
}

std::optional<double> shareNumerator(const schema::ContinuousFeature& feature, const RawTable& table,
                                     std::size_t row, const FeatureMatrix& matrix, size_t rowIdx,
                                     size_t historySize) {
  const auto refs = featureRefs(feature);
  ErrorContext ctx = rowContext(rowIdx, historySize, feature.name);
  return resolveDependency(refs[0], table, row, matrix, rowIdx, feature.name, std::move(ctx));
}

// Share pass: group by `groupBy`, aggregate the scope participants' numerator
// into the denominator, then write `x / denominator` per row (§6.3). `batch`
// uses every same-group row; `prefix` uses the same-group records at or before
// the current row's ordered position; `history_and_self` uses all eligible
// history plus the current row (no other rows from `rows`). Missing group keys
// and empty groups route through the feature MissingSpec.
void applyShareFeatures(const schema::TabularSchema& schema, const RawTable& rows,
                        FeatureMatrix& featureRows, size_t historySize,
                        const ITimezoneProvider& tz) {
  // Reused across share features; each pass resets the N-sized slots below.
  std::vector<size_t> rank;
  std::unordered_map<std::string, std::vector<size_t>> groups;
  std::vector<std::optional<std::string>> rowKey;
  std::vector<bool> rowMissing;

  for (const auto& feature : schema.continuous) {
    if (feature.op != "share") continue;
    const auto& grouping = *feature.grouping;
    const auto& policy = feature.denominator.value_or(schema::DenominatorPolicy{});
    const auto scope = feature.scope.value_or(schema::ShareScope::Batch);
    const auto missingPolicy = feature.aggregateMissing.value_or(schema::AggregateMissing::Skip);
    const bool rejectMissingKey = grouping.missingGroupPolicy == "reject";

    const bool ordered = featureTimeOrdered(feature);
    const auto order = featureOrder(schema, rows, ordered, tz, historySize);
    rank.resize(rows.size());
    for (size_t p = 0; p < order.size(); ++p) rank[order[p]] = p;

    groups.clear();
    rowKey.assign(rows.size(), std::nullopt);
    rowMissing.assign(rows.size(), false);

    for (size_t i = 0; i < rows.size(); ++i) {
      const auto key = groupKey(grouping, rows, i);
      if (!key) {
        if (rejectMissingKey) {
          reject(TabularErrorCode::FeatureInvalid,
                 "share feature \"" + feature.name + "\" has a missing group key (reject policy)",
                 rowContext(i, historySize, feature.name));
        }
        rowMissing[i] = true;
        continue;
      }
      rowKey[i] = *key;
      groups[*key].push_back(i);
    }

    std::unordered_map<std::string, double> batchDenom;
    if (scope == schema::ShareScope::Batch) {
      for (const auto& [key, members] : groups) {
        ShareSamples samples;
        for (size_t j : members) {
          if (const auto n = shareNumerator(feature, rows, j, featureRows, j, historySize)) {
            samples.values.push_back(*n);
          } else {
            samples.hasMissing = true;
          }
        }
        if (const auto agg =
                aggregateShareWithPolicy(*feature.denominatorAggregate, missingPolicy, samples)) {
          batchDenom[key] = *agg;
        }
      }
    }

    for (size_t i = 0; i < rows.size(); ++i) {
      std::optional<double> value;
      if (!rowMissing[i]) {
        const auto numerator = shareNumerator(feature, rows, i, featureRows, i, historySize);
        std::optional<double> denom;
        if (scope == schema::ShareScope::Batch) {
          const auto it = rowKey[i] ? batchDenom.find(*rowKey[i]) : batchDenom.end();
          if (it != batchDenom.end()) denom = it->second;
        } else {
          const auto it = rowKey[i] ? groups.find(*rowKey[i]) : groups.end();
          if (it != groups.end()) {
            ShareSamples participants;
            const auto di = rowDate(schema, rows, i, tz, rowContext(i, historySize, ""));
            for (size_t j : it->second) {
              bool include;
              if (scope == schema::ShareScope::Prefix) {
                include = rank[j] <= rank[i];
              } else {
                include = j < historySize || j == i;
                if (include && j < historySize) {
                  // §6.4.3: a history candidate later than the target row is excluded.
                  const auto dj = rowDate(schema, rows, j, tz, rowContext(j, historySize, ""));
                  if (dj && di &&
                      civilOrdinal(dj->year, dj->month, dj->day) >
                          civilOrdinal(di->year, di->month, di->day)) {
                    include = false;
                  }
                }
              }
              if (include) {
                if (const auto n = shareNumerator(feature, rows, j, featureRows, j, historySize)) {
                  participants.values.push_back(*n);
                } else {
                  participants.hasMissing = true;
                }
              }
            }
            if (const auto agg =
                    aggregateShareWithPolicy(*feature.denominatorAggregate, missingPolicy, participants)) {
              denom = *agg;
            }
          }
        }
        if (numerator && denom) {
          const ErrorContext ctx = rowContext(i, historySize, feature.name);
          if (*denom == 0.0) {
            if (policy.zero == schema::DenomZero::Reject) {
              reject(TabularErrorCode::FeatureInvalid,
                     "share feature \"" + feature.name + "\" has a zero divisor (reject policy)",
                     ctx);
            }
          } else if (*denom < 0.0 && policy.negative == schema::DenomNegative::Reject) {
            reject(TabularErrorCode::FeatureInvalid,
                   "share feature \"" + feature.name + "\" has a negative divisor (reject policy)",
                   ctx);
          } else {
            value = *numerator / *denom;
          }
        }
      }
      if (!value) value = fillFromSpec(feature, rowContext(i, historySize, feature.name));
      if (!value) continue;
      if (!std::isfinite(*value)) {
        reject(TabularErrorCode::NonFiniteValue,
               "share feature \"" + feature.name + "\" produced a non-finite value",
               rowContext(i, historySize, feature.name));
      }
      featureRows.set(i, feature.name, *value);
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
double trendTimeX(const CalendarDate& base, const CalendarDate& d, const std::string& unit) {
  const long long ordBase = civilOrdinal(base.year, base.month, base.day);
  const long long ordD = civilOrdinal(d.year, d.month, d.day);
  if (unit == "week") return static_cast<double>(ordD - ordBase) / 7.0;
  if (unit == "month") return static_cast<double>(d.year * 12 + d.month - (base.year * 12 + base.month));
  if (unit == "year") return static_cast<double>(d.year - base.year);
  return static_cast<double>(ordD - ordBase);
}

std::optional<double> indexSlope(const std::vector<std::pair<double, double>>& pts) {
  const int n = static_cast<int>(pts.size());
  if (n < 2) return std::nullopt;
  double meanX = 0.0, meanY = 0.0;
  for (const auto& [x, y] : pts) {
    meanX += x;
    meanY += y;
  }
  meanX /= static_cast<double>(n);
  meanY /= static_cast<double>(n);
  double cov = 0.0, varX = 0.0;
  for (const auto& [x, y] : pts) {
    const double dx = x - meanX;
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
void applyWindowFeatures(const schema::TabularSchema& schema, const RawTable& rows,
                         FeatureMatrix& featureRows, size_t historySize,
                         const ITimezoneProvider& tz) {
  // Reused across window / cumsum / trend features; each pass resets the slots.
  std::vector<size_t> rank;
  std::vector<std::optional<double>> source;
  std::vector<bool> rowMissing;
  std::unordered_map<std::string, std::vector<size_t>> groups;

  for (const auto& feature : schema.continuous) {
    const bool rolling = feature.op.rfind("rolling_", 0) == 0;
    const bool cumsum = feature.op == "cumsum";
    const bool trend = feature.op == "trend_slope";
    if (!rolling && !cumsum && !trend) continue;

    const auto& grouping = *feature.grouping;
    const bool rejectMissingKey = grouping.missingGroupPolicy == "reject";

    const bool timeOrdered = featureTimeOrdered(feature);
    const auto order = featureOrder(schema, rows, timeOrdered, tz, historySize);
    rank.resize(rows.size());
    for (size_t p = 0; p < order.size(); ++p) rank[order[p]] = p;

    source.assign(rows.size(), std::nullopt);
    rowMissing.assign(rows.size(), false);
    groups.clear();

    for (size_t i = 0; i < rows.size(); ++i) {
      const auto key = groupKey(grouping, rows, i);
      if (!key) {
        if (rejectMissingKey) {
          reject(TabularErrorCode::FeatureInvalid,
                 "window feature \"" + feature.name + "\" has a missing group key (reject policy)",
                 rowContext(i, historySize, feature.name));
        }
        rowMissing[i] = true;
        continue;
      }
      const auto dep = featureRefs(feature)[0];
      source[i] = resolveDependency(dep, rows, i, featureRows, i, feature.name,
                                    rowContext(i, historySize, feature.name));
      if (source[i] && !std::isfinite(*source[i])) source[i] = std::nullopt;
      groups[*key].push_back(i);
    }

    for (auto& [key, indices] : groups) {
      if (timeOrdered) {
        std::stable_sort(indices.begin(), indices.end(), [&](size_t a, size_t b) {
          return rank[a] < rank[b];
        });
      }
      if (cumsum) {
        double running = 0.0;
        bool hasRunning = false;
        std::optional<long long> prevKey;
        const bool resetPeriod = feature.resetPeriod != schema::ResetPeriod::None;
        for (size_t k = 0; k < indices.size(); ++k) {
          const size_t i = indices[k];
          if (resetPeriod) {
            if (const auto td = rowDate(schema, rows, i, tz, rowContext(i, historySize, ""))) {
              const long long key =
                  cumsumPeriodKey(*td, *feature.resetPeriod,
                                  schema.calendar ? &*schema.calendar : nullptr);
              if (prevKey && key != *prevKey) {
                running = 0.0;
                hasRunning = false;
              }
              prevKey = key;
            }
          }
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
          if (!value) value = fillFromSpec(feature, rowContext(i, historySize, feature.name));
          if (!value) continue;
          if (!std::isfinite(*value)) {
            reject(TabularErrorCode::NonFiniteValue,
                   "cumsum feature \"" + feature.name + "\" produced a non-finite value",
                   rowContext(i, historySize, feature.name));
          }
          featureRows.set(i, feature.name, *value);
        }
        continue;
      }

      const size_t size = static_cast<size_t>(feature.window->size);
      const int minPeriods = feature.window->minPeriods;
      const bool duration = feature.window->kind == schema::WindowKind::Duration;
      const bool incremental = feature.window->includeCurrent && !trend && !duration;
      const bool timeAxis = trend && feature.slopeAxis == schema::SlopeAxis::Time;
      std::optional<CalendarDate> baseDate;
      if (timeAxis) {
        for (size_t gi : indices) {
          if (auto bd = rowDate(schema, rows, gi, tz, rowContext(gi, historySize, ""))) { baseDate = bd; break; }
        }
      }
      SlidingWindow win;
      for (size_t k = 0; k < indices.size(); ++k) {
        const size_t i = indices[k];
        const size_t lo = k >= size ? k - size + 1 : 0;

        std::optional<double> value;
        if (duration) {
          const auto td = rowDate(schema, rows, i, tz, rowContext(i, historySize, ""));
          if (td) {
            const long long targetOrd = civilOrdinal(td->year, td->month, td->day);
            const long long leftOrd = durationLeftOrdinal(*td, feature.window->value, feature.window->unit);
            WindowAgg agg;
            std::vector<double> samples;
            for (size_t gj : indices) {
              if (!feature.window->includeCurrent && gj == i) continue;
              if (!source[gj]) continue;
              const auto gjd = rowDate(schema, rows, gj, tz, rowContext(gj, historySize, ""));
              if (!gjd) continue;
              const long long gjOrd = civilOrdinal(gjd->year, gjd->month, gjd->day);
              if (!withinDuration(gjOrd, leftOrd, targetOrd, feature.window->closed)) continue;
              addWindowSample(agg, *source[gj]);
              samples.push_back(*source[gj]);
            }
            if (agg.n >= minPeriods) value = rollingAggregate(feature, agg, samples);
          }
        } else if (incremental) {
          win.evict(lo);
          if (source[i]) win.push(k, *source[i]);
          if (win.count() >= minPeriods) value = slidingAggregate(feature, win);
        } else {
          WindowAgg agg;
          std::vector<std::pair<double, double>> pts;
          std::vector<double> samples;
          for (size_t j = lo; j <= k; ++j) {
            const size_t gi = indices[j];
            if (!feature.window->includeCurrent && gi == indices[k]) continue;
            if (!source[gi]) continue;
            double x = static_cast<double>(j);
            if (timeAxis) {
              const auto dd = rowDate(schema, rows, gi, tz, rowContext(gi, historySize, ""));
              if (!dd || !baseDate) continue;
              x = trendTimeX(*baseDate, *dd, *feature.timeUnit);
            }
            addWindowSample(agg, *source[gi]);
            pts.push_back({x, *source[gi]});
            samples.push_back(*source[gi]);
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
          value = fillFromSpec(feature, rowContext(i, historySize, feature.name));
        }
        if (!value) continue;
        if (!std::isfinite(*value)) {
          reject(TabularErrorCode::NonFiniteValue,
                 "window feature \"" + feature.name + "\" produced a non-finite value",
                 rowContext(i, historySize, feature.name));
        }
        featureRows.set(i, feature.name, *value);
      }
    }
  }
}

// Resolves the schema time column for one row. Missing cell → nullopt; an
// unresolvable cell throws InvalidTime (same contract as time_component).
std::optional<CalendarDate> rowDate(const schema::TabularSchema& schema,
                                    const RawTable& table, std::size_t row,
                                    const ITimezoneProvider& tz,
                                    ErrorContext context = {}) {
  if (!schema.timeColumn) return std::nullopt;
  const CellValue* cell = table.find(row, *schema.timeColumn);
  if (!cell) return std::nullopt;
  CalendarDate date;
  const auto* cal = schema.calendar ? &*schema.calendar : nullptr;
  if (!parseCalendarCell(*cell, cal, tz, date, std::move(context))) return std::nullopt;
  return date;
}

// §6.4.2 secondary sort cell ordering. Missing/blank sorts last; a present
// value orders booleans before numbers before strings, then natural order.
int compareSortCell(const CellValue& a, const CellValue& b) {
  auto rank = [](const CellValue& c) -> int {
    if (std::holds_alternative<std::monostate>(c)) return 3;
    if (std::holds_alternative<bool>(c)) return 0;
    if (std::holds_alternative<double>(c)) return 1;
    return 2;
  };
  const int ra = rank(a), rb = rank(b);
  if (ra != rb) return ra < rb ? -1 : 1;
  if (ra == 3) return 0;
  if (ra == 0) {
    const bool ba = std::get<bool>(a), bb = std::get<bool>(b);
    return (ba == bb) ? 0 : (ba ? 1 : -1);
  }
  if (ra == 1) {
    const double da = std::get<double>(a), db = std::get<double>(b);
    return da < db ? -1 : (da > db ? 1 : 0);
  }
  const auto& sa = std::get<std::string>(a);
  const auto& sb = std::get<std::string>(b);
  return sa < sb ? -1 : (sa > sb ? 1 : 0);
}

// §6.4.2 feature-level ordering. Time-ordered features sort by the timeColumn
// civil ordinal → declared sortBy secondary columns → stable input index;
// rows without a resolvable date sort last. Non-time-ordered features keep the
// original input order (history then rows, unchanged).
std::vector<size_t> featureOrder(const schema::TabularSchema& schema,
                                 const RawTable& rows,
                                 bool timeOrdered, const ITimezoneProvider& tz,
                                 size_t historySize) {
  const size_t n = rows.size();
  std::vector<size_t> order(n);
  std::iota(order.begin(), order.end(), size_t{0});
  if (!timeOrdered || !schema.timeColumn) return order;

  std::vector<std::optional<long long>> ord(n);
  for (size_t i = 0; i < n; ++i) {
    if (const auto d = rowDate(schema, rows, i, tz, rowContext(i, historySize, ""))) {
      ord[i] = civilOrdinal(d->year, d->month, d->day);
    }
  }
  std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
    const auto& oa = ord[a];
    const auto& ob = ord[b];
    if (oa && ob) {
      if (*oa != *ob) return *oa < *ob;
    } else if (oa || ob) {
      return oa.has_value();  // unresolved date sorts last
    }
    for (const auto& col : schema.sortBy) {
      const CellValue* caCell = rows.find(a, col);
      const CellValue* cbCell = rows.find(b, col);
      const CellValue ca = caCell ? *caCell : CellValue{};
      const CellValue cb = cbCell ? *cbCell : CellValue{};
      const int c = compareSortCell(ca, cb);
      if (c != 0) return c < 0;
    }
    return a < b;
  });
  return order;
}

// Whether a feature's candidate sequence follows the time-ordered rule (§6.4.2).
// Pure rows windows keep input order; period features, the time trend axis,
// period-reset cumsum, and the prefix/history share scopes are time-ordered.
bool featureTimeOrdered(const schema::ContinuousFeature& f) {
  if (f.op == "yoy" || f.op == "mom") return true;
  // lag reads the position k steps back in the ordered candidate sequence.
  if (f.op == "lag") return true;
  if (f.op == "trend_slope") return f.slopeAxis == schema::SlopeAxis::Time;
  if (f.op == "cumsum") return f.resetPeriod != schema::ResetPeriod::None;
  if (f.op == "share") {
    return f.scope == schema::ShareScope::Prefix ||
           f.scope == schema::ShareScope::HistoryAndSelf;
  }
  if (f.op.rfind("rolling_", 0) == 0 && f.window) {
    return f.window->kind == schema::WindowKind::Duration;
  }
  return false;
}

// Whether `cand` falls in the period immediately before `target` (§6.9
// calendar_period): yoy matches the prior calendar year, mom the prior
// calendar month (wrapping across year boundaries).
bool priorPeriod(const CalendarDate& target, const CalendarDate& cand, schema::PeriodKind kind) {
  if (kind == schema::PeriodKind::Year) return cand.year == target.year - 1;
  return cand.year * 12 + cand.month == target.year * 12 + target.month - 1;
}

// Calendar distance from a past `cand` to the `target`, expressed in the
// nearest-tolerance unit (§6.9). Positive when cand precedes target.
double periodDistance(const CalendarDate& target, const CalendarDate& cand, const std::string& unit) {
  const long long tOrd = civilOrdinal(target.year, target.month, target.day);
  const long long cOrd = civilOrdinal(cand.year, cand.month, cand.day);
  if (unit == "week") return static_cast<double>(tOrd - cOrd) / 7.0;
  if (unit == "month") {
    return static_cast<double>(target.year * 12 + target.month - (cand.year * 12 + cand.month));
  }
  if (unit == "year") return static_cast<double>(target.year - cand.year);
  return static_cast<double>(tOrd - cOrd);
}

// Same-calendar-position match (§6.9): the candidate is in the prior period
// (checked by the caller) and occupies the same intra-period position. A
// position that does not exist in the prior period clamps to its last day; the
// leap day 2/29 maps to the previous day 2/28 (leapDayPolicy=previous_day).
bool samePositionMatch(const CalendarDate& target, const CalendarDate& cand, schema::PeriodKind kind) {
  if (kind == schema::PeriodKind::Month) {
    const int last = daysInMonth(cand.year, cand.month);
    return cand.day == std::min(target.day, last);
  }
  if (target.month == 2 && target.day == 29) {
    return cand.month == 2 && cand.day == 28;
  }
  const int yearLen = isLeapYear(cand.year) ? 366 : 365;
  return cand.dayOfYear == std::min(target.dayOfYear, yearLen);
}

// Left-boundary civil ordinal for a trailing duration window (calendar month/
// year arithmetic, clamped to the boundary month's last day; §6.4.1).
long long durationLeftOrdinal(const CalendarDate& target, double value, const std::string& unit) {
  const long long tOrd = civilOrdinal(target.year, target.month, target.day);
  if (unit == "day") return tOrd - static_cast<long long>(std::round(value));
  if (unit == "week") return tOrd - static_cast<long long>(std::round(value * 7.0));
  if (unit == "month") {
    const int total = target.year * 12 + (target.month - 1) - static_cast<int>(std::round(value));
    const int ly = total / 12;
    const int lm = total % 12 + 1;
    const int lday = std::min(target.day, daysInMonth(ly, lm));
    return civilOrdinal(ly, lm, lday);
  }
  const int ly = target.year - static_cast<int>(std::round(value));
  const int lday = std::min(target.day, daysInMonth(ly, target.month));
  return civilOrdinal(ly, target.month, lday);
}

// Whether a candidate ordinal falls in the trailing duration interval under
// the configured closed boundary. Future candidates are always excluded.
bool withinDuration(long long candOrd, long long leftOrd, long long targetOrd,
                    const std::string& closed) {
  if (candOrd > targetOrd) return false;
  if (closed == "right") return candOrd > leftOrd;  // (left, target]
  if (closed == "left") return candOrd >= leftOrd && candOrd < targetOrd;  // [left, target)
  return candOrd >= leftOrd;                            // [left, target]
}

// Period identity for a period-reset cumsum (§6.8). Week / fiscal-year keys
// derive from the configured calendar; the parser guarantees one is present.
long long cumsumPeriodKey(const CalendarDate& d, schema::ResetPeriod period,
                          const schema::CalendarSpec* cal) {
  switch (period) {
    case schema::ResetPeriod::Day:
      return civilOrdinal(d.year, d.month, d.day);
    case schema::ResetPeriod::Month:
      return d.year * 12 + d.month;
    case schema::ResetPeriod::Quarter:
      return d.year * 4 + ((d.month - 1) / 3);
    case schema::ResetPeriod::Year:
      return d.year;
    case schema::ResetPeriod::Week: {
      int weekYear, weekNumber;
      calendarWeek(d, cal->weekStart, weekYear, weekNumber);
      return weekYear * 100 + weekNumber;
    }
    case schema::ResetPeriod::FiscalYear:
      return fiscalYearKey(d, cal->fiscalYearStartMonth);
    default:
      return 0;
  }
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
// reference (§6.9). History rows are eligible candidates, but per §6.4.3 a
// target row only uses records no later than its own date.
void applyPeriodFeatures(const schema::TabularSchema& schema, const RawTable& rows,
                         FeatureMatrix& featureRows, size_t historySize, const ITimezoneProvider& tz,
                         bool usesFutureRows) {
  // Reused across yoy / mom features; each pass resets the slots.
  std::vector<std::optional<std::string>> key;
  std::vector<std::optional<CalendarDate>> date;
  std::vector<std::optional<double>> source;
  std::vector<bool> rowMissing;

  for (const auto& feature : schema.continuous) {
    if (feature.op != "yoy" && feature.op != "mom") continue;

    const auto& match = *feature.match;
    const auto& grouping = match.grouping;
    const bool rejectMissingKey = grouping.missingGroupPolicy == "reject";
    const auto& policy = feature.denominator.value_or(schema::DenominatorPolicy{});
    const auto missingPolicy = feature.aggregateMissing.value_or(schema::AggregateMissing::Skip);

    key.assign(rows.size(), std::nullopt);
    date.assign(rows.size(), std::nullopt);
    source.assign(rows.size(), std::nullopt);
    rowMissing.assign(rows.size(), false);

    for (size_t i = 0; i < rows.size(); ++i) {
      const auto group = groupKey(grouping, rows, i);
      if (!group) {
        if (rejectMissingKey) {
          reject(TabularErrorCode::FeatureInvalid,
                 "period feature \"" + feature.name + "\" has a missing group key (reject policy)",
                 rowContext(i, historySize, feature.name));
        }
        rowMissing[i] = true;
        continue;
      }
      key[i] = *group;
      date[i] = rowDate(schema, rows, i, tz, rowContext(i, historySize, ""));
      if (!date[i]) {
        rowMissing[i] = true;
        continue;
      }
      const auto dep = featureRefs(feature)[0];
      source[i] = resolveDependency(dep, rows, i, featureRows, i, feature.name,
                                    rowContext(i, historySize, feature.name));
      if (source[i] && !std::isfinite(*source[i])) source[i] = std::nullopt;
    }

    for (size_t i = 0; i < rows.size(); ++i) {
      if (rowMissing[i]) continue;
      std::optional<double> value;
      if (source[i]) {
        const auto& align = feature.alignment.value_or(schema::PeriodAlignment{});
        const bool nearest = align.kind == schema::AlignmentKind::Nearest;
        std::vector<std::pair<double, double>> near;  // distance, value (nearest only)
        std::vector<double> candidates;
        bool matched = false;     // a same-group record matches the prior-period slot
        bool hasMissing = false;  // a matched record's source value was absent
        for (size_t j = 0; j < rows.size(); ++j) {
          if (j == i || rowMissing[j] || !key[j] || !date[j]) continue;
          if (*key[j] != *key[i]) continue;
          matched = true;
          if (!source[j]) { hasMissing = true; continue; }
          // §6.4.3: without future-row access, skip candidates later than the
          // target row; same timestamp stays eligible (tie-break by stable
          // input order, not dropped). With usesFutureRows, nearest may draw on
          // later siblings within the tolerance.
          const long long targetOrd = civilOrdinal(date[i]->year, date[i]->month, date[i]->day);
          const long long candOrd = civilOrdinal(date[j]->year, date[j]->month, date[j]->day);
          const bool pastOnly = !usesFutureRows;
          if (pastOnly && candOrd > targetOrd) continue;
          if (nearest) {
            const double d = periodDistance(*date[i], *date[j], align.nearestUnit);
            const double absD = std::fabs(d);
            if (absD <= align.nearestValue && (!pastOnly || d >= 0.0)) {
              near.push_back({absD, *source[j]});
            }
          } else if (align.kind == schema::AlignmentKind::SameCalendarPosition) {
            if (priorPeriod(*date[i], *date[j], *feature.period) &&
                samePositionMatch(*date[i], *date[j], *feature.period)) {
              candidates.push_back(*source[j]);
            }
          } else if (priorPeriod(*date[i], *date[j], *feature.period)) {
            candidates.push_back(*source[j]);
          }
        }
        if (nearest) {
          double minDist = std::numeric_limits<double>::infinity();
          for (const auto& [d, v] : near) minDist = std::min(minDist, d);
          for (const auto& [d, v] : near) {
            if (d == minDist) candidates.push_back(v);
          }
        }
        if (match.onMultiple == "reject" && candidates.size() > 1) {
          reject(TabularErrorCode::MatchMultipleCandidates,
                 "period feature \"" + feature.name + "\" matched multiple same-period candidates",
                 rowContext(i, historySize, feature.name));
        }
        std::optional<double> reference;
        if (missingPolicy == schema::AggregateMissing::Propagate && hasMissing) {
          reference = std::nullopt;  // a matched participant is absent: reference is untrustworthy
        } else {
          reference = periodAggregate(match.aggregate, candidates);
        }
        if (!reference) {
          // missingPeriod=reject fires only when no prior-period record matched at
          // all; a matched-but-unavailable reference (skip all-missing or propagate
          // pollution) routes to missing rather than a hard reject.
          if (!matched && feature.missingPeriod == schema::MissingPeriod::Reject) {
            reject(TabularErrorCode::FeatureInvalid,
                   "period feature \"" + feature.name + "\" has no reference for the period",
                   rowContext(i, historySize, feature.name));
          }
          value = std::nullopt;
        } else {
          const ErrorContext ctx = rowContext(i, historySize, feature.name);
          if (*reference == 0.0) {
            if (policy.zero == schema::DenomZero::Reject) {
              reject(TabularErrorCode::FeatureInvalid,
                     "period feature \"" + feature.name + "\" has a zero reference (reject policy)",
                     ctx);
            }
          } else if (*reference < 0.0 && policy.negative == schema::DenomNegative::Reject) {
            reject(TabularErrorCode::FeatureInvalid,
                   "period feature \"" + feature.name + "\" has a negative reference (reject policy)",
                   ctx);
          } else {
            value = (*source[i] - *reference) / *reference;
          }
        }
      }
      if (!value) value = fillFromSpec(feature, rowContext(i, historySize, feature.name));
      if (!value) continue;
      if (!std::isfinite(*value)) {
        reject(TabularErrorCode::NonFiniteValue,
               "period feature \"" + feature.name + "\" produced a non-finite value",
               rowContext(i, historySize, feature.name));
      }
      featureRows.set(i, feature.name, *value);
    }
  }
}

// Computes the operator result from already-resolved input values. std::nullopt
// means the operator produced a missing value; a reject-policy violation throws.
// §16.4.1 lag: the dependency value k positions back in the time-ordered
// candidate sequence, inside the same group. The pass runs after the window and
// period passes so a lag may read any earlier-computed node. Positions before k
// (and positions whose group has fewer than k+1 earlier members) are missing and
// route through the feature MissingSpec like every other batch operator.
void applyLagFeatures(const schema::TabularSchema& schema, const RawTable& rows,
                      FeatureMatrix& featureRows, size_t historySize,
                      const ITimezoneProvider& tz) {
  std::vector<size_t> rank;
  std::vector<std::optional<std::string>> key;

  for (const auto& feature : schema.continuous) {
    if (feature.op != "lag") continue;

    const size_t steps = static_cast<size_t>(feature.lagSteps);
    const bool grouped = feature.grouping.has_value();
    const bool rejectMissingKey = grouped && feature.grouping->missingGroupPolicy == "reject";

    const auto order = featureOrder(schema, rows, /*timeOrdered=*/true, tz, historySize);
    rank.resize(rows.size());
    for (size_t p = 0; p < order.size(); ++p) rank[order[p]] = p;

    key.assign(rows.size(), std::nullopt);
    std::vector<bool> rowMissing(rows.size(), false);
    std::unordered_map<std::string, std::vector<size_t>> groups;
    for (size_t i = 0; i < rows.size(); ++i) {
      if (grouped) {
        const auto group = groupKey(*feature.grouping, rows, i);
        if (!group) {
          if (rejectMissingKey) {
            reject(TabularErrorCode::FeatureInvalid,
                   "lag feature \"" + feature.name + "\" has a missing group key (reject policy)",
                   rowContext(i, historySize, feature.name));
          }
          rowMissing[i] = true;
          continue;
        }
        key[i] = *group;
        groups[*group].push_back(i);
      } else {
        groups[std::string()].push_back(i);
      }
    }

    for (auto& [groupKeyName, indices] : groups) {
      std::stable_sort(indices.begin(), indices.end(),
                       [&](size_t a, size_t b) { return rank[a] < rank[b]; });
      const auto dep = featureRefs(feature)[0];
      for (size_t p = 0; p < indices.size(); ++p) {
        const size_t target = indices[p];
        if (rowMissing[target]) continue;
        const auto ctx = rowContext(target, historySize, feature.name);
        std::optional<double> value;
        if (p >= steps) {
          const size_t previous = indices[p - steps];
          if (!rowMissing[previous]) {
            value = resolveDependency(dep, rows, previous, featureRows, previous, feature.name, ctx);
          }
        }
        if (value && !std::isfinite(*value)) value = std::nullopt;
        if (!value) value = fillFromSpec(feature, ctx);
        if (!value) continue;
        featureRows.set(target, feature.name, *value);
      }
    }
  }
}

std::optional<double> computeOperator(const schema::ContinuousFeature& feature,
                                      const std::vector<double>& inputs, ErrorContext context = {}) {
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
             "feature \"" + feature.name + "\" has a zero divisor (reject policy)",
             std::move(context));
    }
    if (divisor < 0.0 && policy.negative == schema::DenomNegative::Reject) {
      reject(TabularErrorCode::FeatureInvalid,
             "feature \"" + feature.name + "\" has a negative divisor (reject policy)",
             std::move(context));
    }
    return numerator / divisor;
  }

  reject(TabularErrorCode::TransformInvalid,
         "operator \"" + feature.op + "\" is not implemented in this slice");
}

}  // namespace

FeatureEngine::FeatureEngine(
    const schema::TabularSchema& schema,
    const std::unordered_map<std::string, engine::VocabLookup>& vocabs,
    const engine::ITimezoneProvider* tz, bool usesFutureRows)
    : schema_(schema),
      vocabs_(vocabs),
      tz_(tz != nullptr ? *tz : defaultUtcProvider()),
      usesFutureRows_(usesFutureRows) {
  names_.reserve(schema.continuous.size() + schema.categorical.size());
  for (const auto& feature : schema.continuous) {
    index_.emplace(feature.name, names_.size());
    names_.push_back(feature.name);
  }
  for (const auto& feature : schema.categorical) {
    index_.emplace(feature.name, names_.size());
    names_.push_back(feature.name);
  }
}

FeatureMatrix FeatureEngine::compute(const RawTable& rows,
                                     const RawTable* history) const {
  std::unordered_map<std::string, const schema::ContinuousFeature*> byName;
  for (const auto& feature : schema_.continuous) byName.emplace(feature.name, &feature);

  const RawTable emptyHistory;
  const RawTable& hist = history ? *history : emptyHistory;
  if (schema_.rowKey) validateRowKeys(hist, rows, *schema_.rowKey);

  // §6.4.2: history rows precede rows in the combined candidate sequence; the
  // returned matrix covers rows only. With no history the sequence is `rows`
  // itself, so reference it directly instead of rebuilding a second table.
  RawTable combinedStorage;
  const RawTable* combinedPtr;
  if (hist.empty()) {
    combinedPtr = &rows;
  } else {
    combinedStorage = RawTable::concat(hist, rows);
    combinedPtr = &combinedStorage;
  }
  const RawTable& combined = *combinedPtr;

  const std::size_t width = names_.size();
  if (width != 0 && combined.size() > std::numeric_limits<std::size_t>::max() / width) {
    reject(TabularErrorCode::BatchTooLarge,
           "combined feature matrix elements overflow");
  }
  FeatureMatrix matrix;
  matrix.names = names_;
  matrix.index = index_;
  matrix.data.assign(combined.size() * width, std::numeric_limits<double>::quiet_NaN());

  for (std::size_t rowIdx = 0; rowIdx < combined.size(); ++rowIdx) {
    // Walk the topological order (§5.10); fall back to declaration order if the
    // order is absent. A `feature` dependency reads a value already placed in the
    // matrix by an earlier node.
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
                              feature.op == "yoy" || feature.op == "mom" ||
                              feature.op == "lag";
      if (batchLevel) continue;

      std::optional<double> value;
      const ErrorContext ctx = rowContext(rowIdx, hist.size(), feature.name);
      if (feature.op == "time_component") {
        CellValue dateCell = std::monostate{};
        if (resolveDateCell(feature, combined, rowIdx, dateCell)) {
          CalendarDate date;
          const auto* cal = schema_.calendar ? &*schema_.calendar : nullptr;
          if (parseCalendarCell(dateCell, cal, tz_, date, ctx)) {
            value = dateComponentValue(*feature.timeComponent, date, feature.baseDate, ctx);
          }
        }
      } else {
        std::vector<double> inputs;
        bool missing = false;
        for (const auto& ref : featureRefs(feature)) {
          const auto dependency = resolveDependency(ref, combined, rowIdx, matrix, rowIdx, feature.name, ctx);
          if (!dependency) {
            missing = true;
            break;
          }
          inputs.push_back(*dependency);
        }
        if (!missing) value = computeOperator(feature, inputs, ctx);
      }

      // §5.8 order: operator -> first MissingSpec fill -> transform pipeline ->
      // one more MissingSpec pass for transform-produced missing -> binding.
      if (!value) value = fillFromSpec(feature, ctx);
      if (!value) continue;

      for (const auto& transform : feature.transform) {
        auto next = applyTransform(transform, *value, ctx);
        if (!next) {
          value = fillFromSpec(feature, ctx);  // second pass, same MissingSpec
          break;
        }
        value = next;
      }
      if (!value) continue;
      if (!std::isfinite(*value)) {
        reject(TabularErrorCode::NonFiniteValue,
               "feature \"" + feature.name + "\" produced a non-finite value", ctx);
      }
      matrix.set(rowIdx, feature.name, *value);
    }

    for (const auto& feature : schema_.categorical) {
      const ErrorContext catCtx = rowContext(rowIdx, hist.size(), feature.name);
      const auto vocab = vocabs_.find(feature.name);
      if (vocab == vocabs_.end()) {
        reject(TabularErrorCode::FeatureInvalid,
               "categorical feature \"" + feature.name + "\" has no loaded vocabulary", catCtx);
      }
      CellValue cell = std::monostate{};
      if (const CellValue* cellPtr = combined.find(rowIdx, feature.source)) cell = *cellPtr;
      const int id = vocab->second.lookup(cell, feature.unknownId, feature.missingId, catCtx);
      // The matrix slot key is the feature name only; the raw source column is a
      // read-only input cell and must not be written back as an output key.
      matrix.set(rowIdx, feature.name, static_cast<double>(id));
    }
  }

  // Batch-scope share aggregates run over the resolved combined sequence after
  // every single-row feature and categorical encoding are in place.
  applyShareFeatures(schema_, combined, matrix, hist.size(), tz_);
  // Rolling / cumsum / trend_slope windows run after share so a numerator may
  // read an earlier computed node in the DAG.
  applyWindowFeatures(schema_, combined, matrix, hist.size(), tz_);
  // yoy / mom period matching runs after the window pass.
  applyPeriodFeatures(schema_, combined, matrix, hist.size(), tz_, usesFutureRows_);
  // Positional lag reads the already-resolved dependency k positions earlier.
  applyLagFeatures(schema_, combined, matrix, hist.size(), tz_);

  // Feature rows for the trailing `rows` segment only (§6.7); history rows are
  // context and are not returned. With no history the matrix already covers
  // `rows` only, so move it out directly instead of copying an equal N×F block.
  if (hist.empty()) {
    return matrix;
  }
  FeatureMatrix result;
  result.names = names_;
  result.index = index_;
  result.data.resize(rows.size() * width);
  for (std::size_t i = 0; i < rows.size(); ++i) {
    const std::size_t src = hist.size() + i;
    std::copy(matrix.data.begin() + src * width, matrix.data.begin() + (src + 1) * width,
              result.data.begin() + i * width);
  }
  return result;
}

namespace {

// Features the streaming path can resolve without cross-chunk state beyond the
// carried StreamState. BatchClosure operators are already rejected at
// construction; the remaining incremental features not yet ported here reject
// with ConfigInvalid rather than silently drifting from the batch semantics.
bool streamingSupported(const schema::ContinuousFeature& f) {
  if (f.op == "cumsum") return true;
  if (f.op.rfind("rolling_", 0) == 0) {
    return f.window && f.window->kind == schema::WindowKind::Rows;
  }
  if (f.op == "share") {
    const auto scope = f.scope.value_or(schema::ShareScope::Batch);
    return scope != schema::ShareScope::Batch;  // prefix / history_and_self
  }
  // raw / difference / ratio / unit_price / time_component and transforms are
  // stateless; trend_slope (index axis) is not ported in this slice.
  return f.op != "trend_slope" && f.op != "yoy" && f.op != "mom" && f.op != "lag";
}

}  // namespace

StreamingFeatureEngine::StreamingFeatureEngine(
    const schema::TabularSchema& schema,
    const std::unordered_map<std::string, engine::VocabLookup>& vocabs,
    const engine::ITimezoneProvider* tz, [[maybe_unused]] bool usesFutureRows,
    const BatchLimits& limits)
    : schema_(schema),
      vocabs_(vocabs),
      tz_(tz != nullptr ? *tz : defaultUtcProvider()),
      limits_(limits) {
  names_.reserve(schema.continuous.size() + schema.categorical.size());
  for (const auto& feature : schema.continuous) {
    index_.emplace(feature.name, names_.size());
    names_.push_back(feature.name);
  }
  for (const auto& feature : schema.categorical) {
    index_.emplace(feature.name, names_.size());
    names_.push_back(feature.name);
  }

  const StreamingPolicy policy = classifyStreaming(schema_);
  if (policy.hasBatchClosure) {
    reject(TabularErrorCode::ConfigInvalid,
           "schema contains a batch-closure feature that cannot run on the "
           "streaming chunk path");
  }
  for (const auto& feature : schema_.continuous) {
    if (!streamingSupported(feature)) {
      reject(TabularErrorCode::ConfigInvalid,
             "feature \"" + feature.name + "\" op \"" + feature.op +
                 "\" is not supported on the streaming chunk path");
    }
  }
}

void StreamingFeatureEngine::resetStream() {
  state_ = StreamState{};
  draft_.reset();
}

void StreamingFeatureEngine::commitDraft() {
  if (draft_.has_value()) {
    state_ = std::move(*draft_);
    draft_.reset();
  }
}

FeatureMatrix StreamingFeatureEngine::processChunk(const RawTable& rows) {
  const std::size_t width = names_.size();
  FeatureMatrix matrix;
  matrix.names = names_;
  matrix.index = index_;
  matrix.data.assign(rows.size() * width, std::numeric_limits<double>::quiet_NaN());
  if (rows.empty()) return matrix;

  // Copy the durable state into a draft; the incremental pass mutates the draft
  // only. `commitDraft()` promotes it after the tensor build and ORT run succeed;
  // any failure discards the draft and leaves `state_` unchanged.
  draft_ = state_;
  resolveChunkRows(rows, matrix);
  applyStreamingIncremental(rows, matrix, *draft_);
  return matrix;
}

void StreamingFeatureEngine::resolveChunkRows(const RawTable& rows,
                                              FeatureMatrix& matrix) {
  std::unordered_map<std::string, const schema::ContinuousFeature*> byName;
  for (const auto& feature : schema_.continuous) byName.emplace(feature.name, &feature);

  for (std::size_t rowIdx = 0; rowIdx < rows.size(); ++rowIdx) {
    const std::vector<std::string>& order = schema_.executionOrder;
    for (const auto& name : order) {
      const auto found = byName.find(name);
      if (found == byName.end()) continue;
      const auto& feature = *found->second;

      const bool batchLevel = feature.op == "share" || feature.op.rfind("rolling_", 0) == 0 ||
                              feature.op == "cumsum" || feature.op == "trend_slope" ||
                              feature.op == "yoy" || feature.op == "mom" ||
                              feature.op == "lag";
      if (batchLevel) continue;

      ErrorContext ctx;
      ctx.feature = feature.name;
      ctx.source = RowSource::Rows;
      ctx.rowIndex = rowIdx;

      std::optional<double> value;
      if (feature.op == "time_component") {
        CellValue dateCell = std::monostate{};
        if (resolveDateCell(feature, rows, rowIdx, dateCell)) {
          CalendarDate date;
          const auto* cal = schema_.calendar ? &*schema_.calendar : nullptr;
          if (parseCalendarCell(dateCell, cal, tz_, date, ctx)) {
            value = dateComponentValue(*feature.timeComponent, date, feature.baseDate, ctx);
          }
        }
      } else {
        std::vector<double> inputs;
        bool missing = false;
        for (const auto& ref : featureRefs(feature)) {
          const auto dependency =
              resolveDependency(ref, rows, rowIdx, matrix, rowIdx, feature.name, ctx);
          if (!dependency) {
            missing = true;
            break;
          }
          inputs.push_back(*dependency);
        }
        if (!missing) value = computeOperator(feature, inputs, ctx);
      }

      if (!value) value = fillFromSpec(feature, ctx);
      if (!value) continue;

      for (const auto& transform : feature.transform) {
        auto next = applyTransform(transform, *value, ctx);
        if (!next) {
          value = fillFromSpec(feature, ctx);
          break;
        }
        value = next;
      }
      if (!value) continue;
      if (!std::isfinite(*value)) {
        reject(TabularErrorCode::NonFiniteValue,
               "feature \"" + feature.name + "\" produced a non-finite value", ctx);
      }
      matrix.set(rowIdx, feature.name, *value);
    }

    for (const auto& feature : schema_.categorical) {
      ErrorContext catCtx;
      catCtx.feature = feature.name;
      catCtx.source = RowSource::Rows;
      catCtx.rowIndex = rowIdx;
      const auto vocab = vocabs_.find(feature.name);
      if (vocab == vocabs_.end()) {
        reject(TabularErrorCode::FeatureInvalid,
               "categorical feature \"" + feature.name + "\" has no loaded vocabulary", catCtx);
      }
      CellValue cell = std::monostate{};
      if (const CellValue* cellPtr = rows.find(rowIdx, feature.source)) cell = *cellPtr;
      const int id = vocab->second.lookup(cell, feature.unknownId, feature.missingId, catCtx);
      matrix.set(rowIdx, feature.name, static_cast<double>(id));
    }
  }
}

namespace {

void streamingCumsum(const schema::TabularSchema& schema, const RawTable& rows,
                      FeatureMatrix& matrix, StreamState& state, const ITimezoneProvider& tz,
                      const BatchLimits& limits) {
  for (const auto& feature : schema.continuous) {
    if (feature.op != "cumsum") continue;
    const auto& grouping = *feature.grouping;
    const bool rejectMissingKey = grouping.missingGroupPolicy == "reject";
    const bool resetPeriod = feature.resetPeriod != schema::ResetPeriod::None;
    const auto* cal = schema.calendar ? &*schema.calendar : nullptr;

    auto& groups = state.features[feature.name].cumsum;
    for (std::size_t i = 0; i < rows.size(); ++i) {
      const auto key = groupKey(grouping, rows, i);
      if (!key) {
        if (rejectMissingKey) {
          reject(TabularErrorCode::FeatureInvalid,
                 "cumsum feature \"" + feature.name + "\" has a missing group key (reject policy)",
                 rowContext(i, 0, feature.name));
        }
        continue;
      }
      const auto dep = featureRefs(feature)[0];
      std::optional<double> source =
          resolveDependency(dep, rows, i, matrix, i, feature.name, rowContext(i, 0, feature.name));
      if (source && !std::isfinite(*source)) source = std::nullopt;

      CumSumState& st = streamGroupSlot(groups, *key, state, limits, rowContext(i, 0, feature.name));
      if (resetPeriod) {
        if (const auto td = rowDate(schema, rows, i, tz, rowContext(i, 0, ""))) {
          const long long pk = cumsumPeriodKey(*td, *feature.resetPeriod, cal);
          if (st.prevKey && pk != *st.prevKey) {
            st.running = 0.0;
            st.hasRunning = false;
          }
          st.prevKey = pk;
        }
      }
      if (source) {
        st.running += *source;
        st.hasRunning = true;
      }

      std::optional<double> value;
      if (!feature.includeCurrent) {
        if (st.hasRunning) value = st.running - (source.value_or(0.0));
      } else if (source) {
        value = st.running;
      } else if (feature.missingBehavior == schema::MissingBehavior::SkipContinue) {
        if (st.hasRunning) value = st.running;
      }

      if (!value) value = fillFromSpec(feature, rowContext(i, 0, feature.name));
      if (!value) continue;
      if (!std::isfinite(*value)) {
        reject(TabularErrorCode::NonFiniteValue,
               "cumsum feature \"" + feature.name + "\" produced a non-finite value",
               rowContext(i, 0, feature.name));
      }
      matrix.set(i, feature.name, *value);
    }
  }
}

std::vector<double> rollingValues(const RollingState& st) {
  std::vector<double> values;
  values.reserve(st.samples.size());
  for (const auto& s : st.samples) values.push_back(s.value);
  return values;
}

std::optional<double> rollingAggregateState(const schema::ContinuousFeature& feature,
                                            const RollingState& st) {
  const int n = static_cast<int>(st.samples.size());
  if (n == 0) return std::nullopt;
  double sum = 0.0, min = std::numeric_limits<double>::infinity();
  double max = -std::numeric_limits<double>::infinity();
  for (const auto& s : st.samples) {
    sum += s.value;
    min = std::min(min, s.value);
    max = std::max(max, s.value);
  }
  if (feature.op == "rolling_mean") return sum / static_cast<double>(n);
  if (feature.op == "rolling_min") return min;
  if (feature.op == "rolling_max") return max;
  const auto values = rollingValues(st);
  double variance = std::max(stableVariance(values, *feature.varianceMode), 0.0);
  return feature.op == "rolling_variance" ? variance : std::sqrt(variance);
}

void streamingRolling(const schema::TabularSchema& schema, const RawTable& rows,
                      FeatureMatrix& matrix, StreamState& state, const BatchLimits& limits) {
  for (const auto& feature : schema.continuous) {
    if (feature.op.rfind("rolling_", 0) != 0) continue;
    const auto& grouping = *feature.grouping;
    const bool rejectMissingKey = grouping.missingGroupPolicy == "reject";
    const auto& window = *feature.window;
    const std::size_t size = static_cast<std::size_t>(window.size);
    const int minPeriods = window.minPeriods;
    const bool includeCurrent = window.includeCurrent;

    auto& groups = state.features[feature.name].rolling;
    for (std::size_t i = 0; i < rows.size(); ++i) {
      const auto key = groupKey(grouping, rows, i);
      if (!key) {
        if (rejectMissingKey) {
          reject(TabularErrorCode::FeatureInvalid,
                 "window feature \"" + feature.name + "\" has a missing group key (reject policy)",
                 rowContext(i, 0, feature.name));
        }
        continue;
      }
      const auto dep = featureRefs(feature)[0];
      std::optional<double> source =
          resolveDependency(dep, rows, i, matrix, i, feature.name, rowContext(i, 0, feature.name));
      if (source && !std::isfinite(*source)) source = std::nullopt;

      RollingState& st = streamGroupSlot(groups, *key, state, limits, rowContext(i, 0, feature.name));
      std::optional<double> value;
      if (includeCurrent) {
        if (source) st.samples.push_back({st.nextOrdinal++, *source});
        while (st.samples.size() > size) st.samples.pop_front();
        if (static_cast<int>(st.samples.size()) >= minPeriods) {
          value = rollingAggregateState(feature, st);
        }
      } else {
        if (static_cast<int>(st.samples.size()) >= minPeriods) {
          value = rollingAggregateState(feature, st);
        }
        if (source) st.samples.push_back({st.nextOrdinal++, *source});
        // The batch path computes the excluded-current window over indices
        // [lo, k-1], which retains at most size-1 historical samples; match that
        // slot count rather than the full size window.
        const std::size_t historyCap = size > 1 ? size - 1 : 0;
        while (st.samples.size() > historyCap) st.samples.pop_front();
      }

      if (!value) {
        if (window.insufficient == schema::InsufficientPolicy::Reject) {
          reject(TabularErrorCode::WindowSpecInvalid,
                 "window feature \"" + feature.name + "\" has fewer than minPeriods samples",
                 rowContext(i, 0, feature.name));
        }
        value = fillFromSpec(feature, rowContext(i, 0, feature.name));
      }
      if (!value) continue;
      if (!std::isfinite(*value)) {
        reject(TabularErrorCode::NonFiniteValue,
               "window feature \"" + feature.name + "\" produced a non-finite value",
               rowContext(i, 0, feature.name));
      }
      matrix.set(i, feature.name, *value);
    }
  }
}

std::optional<double> prefixDenominator(schema::ShareAggregate aggregate,
                                         schema::AggregateMissing policy,
                                         const PrefixShareState& st) {
  if (policy == schema::AggregateMissing::Propagate && st.hasMissing) return std::nullopt;
  if (st.count == 0) return std::nullopt;
  switch (aggregate) {
    case schema::ShareAggregate::Sum: return st.sum;
    case schema::ShareAggregate::Mean: return st.sum / static_cast<double>(st.count);
    case schema::ShareAggregate::Max: return st.max;
    case schema::ShareAggregate::Min: return st.min;
  }
  return std::nullopt;
}

void streamingPrefixShare(const schema::TabularSchema& schema, const RawTable& rows,
                          FeatureMatrix& matrix, StreamState& state, const BatchLimits& limits) {
  for (const auto& feature : schema.continuous) {
    if (feature.op != "share") continue;
    const auto scope = feature.scope.value_or(schema::ShareScope::Batch);
    if (scope == schema::ShareScope::Batch) continue;  // rejected at construction
    const auto& grouping = *feature.grouping;
    const auto& policy = feature.denominator.value_or(schema::DenominatorPolicy{});
    const auto missingPolicy = feature.aggregateMissing.value_or(schema::AggregateMissing::Skip);
    const bool rejectMissingKey = grouping.missingGroupPolicy == "reject";
    const bool historyAndSelf = scope == schema::ShareScope::HistoryAndSelf;

    auto& groups = state.features[feature.name].prefix;
    for (std::size_t i = 0; i < rows.size(); ++i) {
      const auto key = groupKey(grouping, rows, i);
      if (!key) {
        if (rejectMissingKey) {
          reject(TabularErrorCode::FeatureInvalid,
                 "share feature \"" + feature.name + "\" has a missing group key (reject policy)",
                 rowContext(i, 0, feature.name));
        }
        continue;
      }
      const auto numerator = shareNumerator(feature, rows, i, matrix, i, 0);

      std::optional<double> denom;
      if (historyAndSelf) {
        // No history rows are carried on the streaming path: the eligible
        // participants collapse to the current row (matches the batch path with
        // an empty history).
        ShareSamples participants;
        if (numerator) participants.values.push_back(*numerator);
        else participants.hasMissing = true;
        denom = aggregateShareWithPolicy(*feature.denominatorAggregate, missingPolicy, participants);
      } else {
        PrefixShareState& st = streamGroupSlot(groups, *key, state, limits, rowContext(i, 0, feature.name));
        if (numerator) {
          st.sum += *numerator;
          ++st.count;
          st.max = std::max(st.max, *numerator);
          st.min = std::min(st.min, *numerator);
        } else {
          st.hasMissing = true;
        }
        denom = prefixDenominator(*feature.denominatorAggregate, missingPolicy, st);
      }

      std::optional<double> value;
      if (numerator && denom) {
        ErrorContext ctx = rowContext(i, 0, feature.name);
        if (*denom == 0.0) {
          if (policy.zero == schema::DenomZero::Reject) {
            reject(TabularErrorCode::FeatureInvalid,
                   "share feature \"" + feature.name + "\" has a zero divisor (reject policy)", ctx);
          }
        } else if (*denom < 0.0 && policy.negative == schema::DenomNegative::Reject) {
          reject(TabularErrorCode::FeatureInvalid,
                 "share feature \"" + feature.name + "\" has a negative divisor (reject policy)", ctx);
        } else {
          value = *numerator / *denom;
        }
      }
      if (!value) value = fillFromSpec(feature, rowContext(i, 0, feature.name));
      if (!value) continue;
      if (!std::isfinite(*value)) {
        reject(TabularErrorCode::NonFiniteValue,
               "share feature \"" + feature.name + "\" produced a non-finite value",
               rowContext(i, 0, feature.name));
      }
      matrix.set(i, feature.name, *value);
    }
  }
}

}  // namespace

void StreamingFeatureEngine::applyStreamingIncremental(const RawTable& rows,
                                                      FeatureMatrix& matrix,
                                                      StreamState& draft) {
  streamingCumsum(schema_, rows, matrix, draft, tz_, limits_);
  streamingRolling(schema_, rows, matrix, draft, limits_);
  streamingPrefixShare(schema_, rows, matrix, draft, limits_);
}

}  // namespace nitro::onnx::tabular::engine
