#pragma once

#include <optional>
#include <string>
#include <vector>

namespace nitro::onnx::tabular::schema {

// Mirror of the TypeScript contract in src/specs/OnnxTabular.nitro.ts (design
// §8, §9.1). These are the parsed schema/manifest shapes the native side owns
// after load. M2 feature operators (single-row, share, rolling, cumsum, trend,
// period) are parsed and executed; fields still deferred are rejected at load.

enum class Task { Classification, Regression, Forecasting };

enum class OutputKind { Probabilities, Logits, Regression };

enum class Activation { Identity, Softmax, Sigmoid };

/** P0 two-dimensional [N, F]; one scalar feature position per column (§8.1.1). */
struct InputBinding {
  std::string name;
  std::string dtype;  // float32 | float16 | int8 | uint8
  // Axis entries: "N" is the dynamic batch axis; every other entry is a fixed
  // integer dimension.
  std::vector<std::string> shape;
  std::vector<std::string> columns;
  // Quantization parameters for an int8/uint8 boundary dtype. Unused for
  // float32 / float16. Declared on the schema; the binder does not read scale /
  // zero-point from internal QLinear nodes of the model graph.
  double scale = 1.0;
  double zeroPoint = 0.0;
};

struct OutputBinding {
  Task task;
  std::string name;
  std::string dtype;  // float32 | float16 | int8 | uint8
  OutputKind kind;
  Activation activation;
  std::optional<int> classAxis;
  std::vector<std::string> labels;
  // Present only for the single-column binary form [N,1].
  std::optional<int> positiveClassIndex;
  // Forecasting: declared prediction horizon H; the output is [N, H]. Zero for
  // classification / regression (§16.4).
  int horizon = 0;
  // Quantization parameters for an int8/uint8 boundary dtype; unused for
  // float32 / float16. Used to dequantize the output back to float before the
  // activation / probability rules apply.
  double scale = 1.0;
  double zeroPoint = 0.0;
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

// share participant scope (§6.3.1): batch / prefix / history_and_self.
enum class ShareScope { Batch, Prefix, HistoryAndSelf };

// share denominator aggregation missing policy (§6.6): Skip drops missing
// participants; Propagate reports the aggregate as missing when any participant
// is missing.
enum class AggregateMissing { Skip, Propagate };

// Calendar policy (§5.6). Carried on the schema so every date resolution,
// ordering, window and period operator shares one configured calendar context.
enum class WeekStart { Monday, Sunday };
enum class TimestampUnit { Second, Millisecond };
enum class LeapDayPolicy { PreviousDay, Omit };
// DST ambiguity / nonexistent time are fixed to reject in this slice; later
// policies extend these enums rather than the load contract.
enum class AmbiguousTimePolicy { Reject };
enum class NonexistentTimePolicy { Reject };

struct CalendarSpec {
  // IANA timezone id (e.g. "America/Los_Angeles"); not an abbreviation or a
  // fixed offset. Rule resolution belongs to the P1 timezone adapter.
  std::string timezone;
  // Format for non-ISO date strings; ISO YYYY-MM-DD always parses as ISO.
  std::string dateFormat;
  TimestampUnit timestampUnit = TimestampUnit::Millisecond;
  WeekStart weekStart = WeekStart::Monday;
  // Fiscal year start month, 1..12; only affects explicit fiscal-year operators.
  int fiscalYearStartMonth = 1;
  LeapDayPolicy leapDay = LeapDayPolicy::PreviousDay;
  AmbiguousTimePolicy ambiguousTime = AmbiguousTimePolicy::Reject;
  NonexistentTimePolicy nonexistentTime = NonexistentTimePolicy::Reject;
};

// Shared grouping attributes (§6.1). An omitted / empty `groupBy` treats the
// whole table as one sequence; `missingGroupPolicy` is required.
struct GroupingSpec {
  std::optional<std::vector<std::string>> groupBy;
  std::string missingGroupPolicy;  // "reject" | "missing"
};

// Window shape (§6.4.1): `rows` keeps N records; `duration` keeps a trailing
// calendar interval.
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

// trend_slope horizontal axis (§6.4.4): index position or calendar time.
enum class SlopeAxis { Index, Time };

// cumsum reset period (§6.8). Week / fiscal_year wait on the start configuration.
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

// Period alignment (§6.9): calendar_period, same_calendar_position, nearest.
enum class AlignmentKind { CalendarPeriod, SameCalendarPosition, Nearest };

struct PeriodAlignment {
  AlignmentKind kind = AlignmentKind::CalendarPeriod;
  // nearest tolerance (used when kind == Nearest).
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
  std::optional<AggregateMissing> aggregateMissing;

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

  // lag (§16.4.1): positional offset k >= 1; the value of the dependency at
  // position i - k inside the same group. Rows before position k are missing.
  int lagSteps = 1;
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
  // Unified calendar context (§5.6); optional at schema level, required by the
  // week / fiscal-year operators that depend on its week-start / fiscal-start.
  std::optional<CalendarSpec> calendar;
  // Continuous-feature names in topological execution order (§5.10); filled by
  // the DAG validation at load. The engine walks this instead of declaration order.
  std::vector<std::string> executionOrder;

  // Forecasting (§16.4): sliding-window slicing parameters. Populated only when
  // task == Forecasting. windowLength L = history steps per window; horizon H =
  // predicted steps per window; stride = window slide step (default 1).
  int windowLength = 0;
  int stride = 1;
  // Supervised target column name (training/export-side alignment; the inference
  // input window never carries future rows). Optional.
  std::optional<std::string> target;

  // §16.4.2 windowing mode. Engine (default) derives windows from one ordered
  // series; Passthrough takes rows already laid out as consecutive blocks of
  // `windowLength` positions (no overlap, stride ignored).
  enum class Windowing { Engine, Passthrough };
  // §16.4.3 input layout. Sequence binds rank-3 [N, L, F]; Flattened binds
  // rank-2 [N, L*F] for models that flatten the window themselves; PerStep binds
  // rank-2 [(N*L), F] for step models (one row per time step, the caller
  // aggregates the L per-window steps back to one horizon row).
  enum class InputLayout { Sequence, Flattened, PerStep };
  // §16.4.7 per-step aggregation: how the L step rows of one window are reduced
  // to a single horizon row. Last (default) takes the final step, Mean / Sum /
  // Max reduce over all L steps.
  enum class StepAggregation { Last, Mean, Sum, Max };
  StepAggregation stepAggregation = StepAggregation::Last;
  // §16.4.4 multi-step mode. Direct runs all H steps in one forward; Recursive
  // feeds each predicted step back and re-derives features for the next step.
  enum class MultiStep { Direct, Recursive };
  Windowing windowing = Windowing::Engine;
  InputLayout inputLayout = InputLayout::Sequence;
  MultiStep multiStep = MultiStep::Direct;
  // §16.4.6 multi-series grouping: raw column carrying the series id. Windows
  // stay inside one series; predictions carry the series id.
  std::optional<std::string> sequenceColumn;
  // §16.4.5 covariate horizon policy: columns whose future values the caller
  // supplies for a recursive run. Every raw column a binding reads must be the
  // feedback column, the time column or listed here.
  std::vector<std::string> knownFutureColumns;
  // Recursive only: the raw column that receives each predicted step.
  std::optional<std::string> feedbackColumn;
};

// §11.4 part ③, manifest-carried model-level activation estimate. It describes
// the peak of the *ONNX graph's* live intermediate tensors for a given batch —
// a model-level coefficient, NOT an upper bound on ORT run memory (kernel
// scratch, EP-fused workspace, the thread pool and session-resident weights are
// outside it). Optional: `present=false` means "unknown", never "zero", and
// leaves the pre-existing admission behaviour unchanged.
struct Part3Estimate {
  // "per-row": peak ≈ fixedBytes + bytesPerRow × batch rows (dynamic batch).
  // "fixed": a static export shape, so the peak is the single fixedBytes value.
  enum class Kind { PerRow, Fixed };
  bool present = false;
  int version = 0;               // estimation-algorithm version, currently 1
  std::string method;            // "onnx-live-tensor-v1"
  Kind kind = Kind::PerRow;
  std::size_t bytesPerRow = 0;
  std::size_t fixedBytes = 0;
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
  Part3Estimate part3Estimate;
};

// Load-time checks that need only the parsed schema (§8.2.1 labels / kind ×
// activation rules). Throws TabularException(ConfigInvalid, ...) on a violation.
void validateOutputBinding(const OutputBinding& output);

}  // namespace nitro::onnx::tabular::schema
