#pragma once

#include <optional>
#include <string>
#include <vector>

namespace nitro::onnx::tabular::schema {

// Mirror of the TypeScript contract in src/specs/OnnxTabular.nitro.ts (design
// §8, §9.1). These are the parsed schema/manifest shapes the native side owns
// after load. The M1 reader accepts only the raw direct-read subset; derived
// operators, categorical encoding and history/window config arrive with the M2
// feature layer and are rejected at load.

enum class Task { Classification, Regression };

enum class OutputKind { Probabilities, Logits, Regression };

enum class Activation { Identity, Softmax, Sigmoid };

/** P0 two-dimensional [N, F]; one scalar feature position per column (§8.1.1). */
struct InputBinding {
  std::string name;
  std::string dtype;
  // Axis entries: "N" is the dynamic batch axis; every other entry is a fixed
  // integer dimension.
  std::vector<std::string> shape;
  std::vector<std::string> columns;
};

struct OutputBinding {
  Task task;
  std::string name;
  std::string dtype;
  OutputKind kind;
  Activation activation;
  std::optional<int> classAxis;
  std::vector<std::string> labels;
  // Present only for the single-column binary form [N,1].
  std::optional<int> positiveClassIndex;
};

struct CategoricalFeature {
  std::string name;
  std::string source;
  std::optional<std::string> vocab;
  int unknownId = 0;
  int missingId = 0;
};

// How a division operator treats a zero / negative divisor (§6.5).
enum class DenomZero { Reject, Missing };
enum class DenomNegative { Allow, Reject };

// A single dependency of a feature (design §5.10). `column` reads a raw input
// row cell; `feature` reads an already-computed feature node in the DAG.
enum class RefKind { Column, Feature };

struct FeatureRef {
  RefKind kind;
  std::string name;
};

// time_component calendar component (§6.2). `days_since` is a civil date
// difference against `baseDate`, not a timestamp/86400 difference (§5.6).
enum class TimeComponent {
  Year,
  Month,
  Quarter,
  Week,
  Weekday,
  DayOfMonth,
  DayOfYear,
  DaysSince
};

// share denominator aggregate (§6.3).
enum class ShareAggregate { Sum, Mean, Max, Min };

// share participant scope (§6.3.1). Only `batch` is implemented in this slice;
// `prefix` / `history_and_self` belong to the window/history phase.
enum class ShareScope { Batch, Prefix, HistoryAndSelf };

// Shared grouping attributes (§6.1). An omitted / empty `groupBy` treats the
// whole table as one sequence; `missingGroupPolicy` is required.
struct GroupingSpec {
  std::optional<std::vector<std::string>> groupBy;
  std::string missingGroupPolicy;  // "reject" | "missing"
};

// Window shape (§6.4.1). Only `rows` is implemented in this slice; `duration`
// windows are rejected at load and arrive with the period/time-axis slice.
enum class WindowKind { Rows, Duration };
enum class InsufficientPolicy { Missing, Reject };

struct WindowSpec {
  WindowKind kind = WindowKind::Rows;
  // rows kind: maximum record count in the window.
  int size = 0;
  // duration kind: calendar window length and unit.
  double value = 0.0;
  std::string unit;  // day | week | month | year
  std::string closed;  // right | left | both
  bool includeCurrent = true;
  int minPeriods = 1;
  InsufficientPolicy insufficient = InsufficientPolicy::Missing;
};

// Rolling variance denominator (§6.4.4): population divides by n, sample by n-1.
enum class VarianceMode { Population, Sample };

// trend_slope horizontal axis (§6.4.4). Only `index` is implemented in this
// slice; the calendar-time axis arrives with the period slice.
enum class SlopeAxis { Index, Time };

// cumsum reset period (§6.8). Only `none` is implemented in this slice.
enum class ResetPeriod { None, Day, Week, Month, Quarter, Year, FiscalYear };

// cumsum missing propagation (§6.8).
enum class MissingBehavior { SkipContinue, PropagateMissing };

// yoy/mom period (§6.9): yoy is year, mom is month.
enum class PeriodKind { Year, Month };

// Same-period candidate aggregate for yoy/mom (§6.9).
enum class PeriodAggregate { Sum, Mean, Max, Min };

struct MatchSpec {
  GroupingSpec grouping;
  PeriodAggregate aggregate;
  std::string onMultiple;  // "aggregate" | "reject"
};

// Period alignment (§6.9). Only `calendar_period` is implemented in this slice;
// `same_calendar_position` and `nearest` are rejected at load.
enum class AlignmentKind { CalendarPeriod, SameCalendarPosition, Nearest };

struct PeriodAlignment {
  AlignmentKind kind = AlignmentKind::CalendarPeriod;
  // nearest tolerance (unused until the nearest slice lands).
  double nearestValue = 0.0;
  std::string nearestUnit;
};

// Reference-missing policy for yoy/mom (§6.9).
enum class MissingPeriod { Missing, Reject };

struct DenominatorPolicy {
  DenomZero zero = DenomZero::Reject;
  DenomNegative negative = DenomNegative::Reject;
};

enum class MissingKind { Fixed, Mean };

struct MissingSpec {
  MissingKind kind = MissingKind::Fixed;
  double value = 0.0;         // kind == Fixed
  double trainingMean = 0.0;  // kind == Mean
};

// Ordered transform pipeline (§5.8). One entry per transform in array order.
enum class TransformKind { Log1p, Clip, Standard, MinMax };
enum class InvalidPolicy { Reject, Missing };

struct TransformSpec {
  TransformKind kind;
  InvalidPolicy onInvalid = InvalidPolicy::Reject;  // log1p only
  double min = 0.0;    // clip / minmax
  double max = 0.0;    // clip / minmax
  double mean = 0.0;    // standard
  double std = 0.0;    // standard
};

// Single-row feature: the operator and its dependencies, divisor policy,
// feature-level missing fill and ordered transform pipeline.
struct ContinuousFeature {
  std::string name;
  std::string op;  // raw | ratio | difference | unit_price | share | time_component | ...
  // Legacy M2-A syntax: raw source-column names only. Mutually exclusive with
  // `inputs` (design §5.10 migration rule).
  std::vector<std::string> source;
  // DAG syntax: explicit column/feature references. When present it replaces
  // `source`; `kind: feature` references another computed feature node.
  std::optional<std::vector<FeatureRef>> inputs;
  std::optional<DenominatorPolicy> denominator;
  std::optional<MissingSpec> missing;
  std::vector<TransformSpec> transform;

  // time_component (§6.2).
  std::optional<TimeComponent> timeComponent;
  std::optional<std::string> baseDate;  // days_since anchor, ISO YYYY-MM-DD

  // share (§6.3).
  std::optional<GroupingSpec> grouping;
  std::optional<ShareAggregate> denominatorAggregate;
  std::optional<ShareScope> scope;

  // rolling windows (§6.4).
  std::optional<WindowSpec> window;
  std::optional<VarianceMode> varianceMode;  // rolling_std / rolling_variance
  std::optional<SlopeAxis> slopeAxis;       // trend_slope
  std::optional<std::string> timeUnit;      // trend_slope time axis
  // cumsum (§6.8).
  std::optional<ResetPeriod> resetPeriod;
  std::optional<MissingBehavior> missingBehavior;
  bool includeCurrent = true;  // cumsum: whether the current row enters the sum

  // yoy / mom period alignment (§6.9).
  std::optional<PeriodKind> period;
  std::optional<PeriodAlignment> alignment;
  std::optional<MatchSpec> match;
  std::optional<MissingPeriod> missingPeriod;
};

struct TabularSchema {
  Task task;
  std::vector<ContinuousFeature> continuous;
  std::vector<CategoricalFeature> categorical;
  std::vector<InputBinding> inputs;
  OutputBinding output;
  // Schema-level time column for time-ordered windows / period operators (§5.7).
  std::optional<std::string> timeColumn;
  std::vector<std::string> sortBy;
  std::optional<std::string> rowKey;
  // Continuous-feature names in topological execution order (§5.10); filled by
  // the DAG validation at load. The engine walks this instead of declaration order.
  std::vector<std::string> executionOrder;
};

// §14.1 manifest. Hashes are computed over raw file bytes.
struct Manifest {
  std::string schemaRevision;
  std::string schemaSha256;
  std::string modelSha256;
  // Package-relative model file name; empty means the conventional `model.onnx`.
  std::string modelFile;
  bool usesFutureRows = false;
  std::vector<std::pair<std::string, std::string>> assets;  // path -> sha256
};

// Load-time checks that need only the parsed schema (§8.2.1 labels / kind ×
// activation rules). Throws TabularException(ConfigInvalid, ...) on a violation.
void validateOutputBinding(const OutputBinding& output);

}  // namespace nitro::onnx::tabular::schema
