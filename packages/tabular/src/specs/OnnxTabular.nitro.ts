// ------------------------------------------------------------------------------
// Nitro TypeScript specifications for @react-native-nitro-onnx/tabular.
//
// Contract: dev/tabular-design.md v0.6 §8 (input/output binding), §9 (Nitro
// contract). Rows cross the boundary as plain records; the semantic feature
// layer produces a feature-name -> scalar map, and the binding layer maps that
// onto the model's actual inputs. The model family and tensor layout stay out
// of the feature layer.
//
// Feature scope (M2): single-row operators (`difference` / `ratio` /
// `unit_price` / `time_component`), the ordered transform pipeline,
// categorical vocab encoding, share scopes, `rows`/`duration` rolling windows,
// `cumsum`, `trend_slope`, `yoy`/`mom` period growth, and explicit history
// rows. A `feature` dependency may reference a single-row node only; batch-
// scope outputs are not visible to other nodes. See the README "Boundary".
//
// Every data-returning method is async; the factory creates the session object
// synchronously. Schema/metadata/session errors surface as a coded rejection
// (see ../internal/errors.js).
// ------------------------------------------------------------------------------

import type { HybridObject } from "react-native-nitro-modules";

/** Both platforms implement tabular objects in C++. */
export type TabularPlatforms = { ios: "c++"; android: "c++" };

// ------------------------------------------------------------------------------
// Values and rows
// ------------------------------------------------------------------------------

/** A cell carried across the boundary. `number` is an IEEE-754 double. */
export type CellValue = string | number | boolean | null;

/** Columnar input batch: keys are raw source-column names, each mapping to its
 *  cell vector ordered by row. The engine still materializes per-row maps this
 *  slice; the columnar layout removes the per-row map on the JS boundary. */
export type TabularBatch = Record<string, CellValue[]>;

// ------------------------------------------------------------------------------
// Resource paths (design §5.3)
// ------------------------------------------------------------------------------

export type ModelPathBase = "resource" | "bundle" | "asset" | "absolute";

/**
 * Where a model-package asset lives. `materialize` is a performance hint only:
 * when the platform must materialize before ORT can access it, Native copies
 * the asset anyway; a `false` here cannot disable accessibility or TOCTOU
 * protection (design §5.3 / §5.4).
 */
export interface ModelPath {
  path: string;
  base: ModelPathBase;
  materialize?: boolean;
}

// ------------------------------------------------------------------------------
// Window / grouping / matching (design §6.1, §6.4)
// ------------------------------------------------------------------------------

export type InsufficientPolicy = "missing" | "reject";
export type CalendarUnit = "day" | "week" | "month" | "year";

export type WindowSpec =
  | {
      kind: "rows";
      size: number;
      includeCurrent: boolean;
      minPeriods: number;
      insufficient: InsufficientPolicy;
    }
  | {
      kind: "duration";
      value: number;
      unit: CalendarUnit;
      direction: "trailing";
      closed: "right" | "left" | "both";
      includeCurrent: boolean;
      minPeriods: number;
      insufficient: InsufficientPolicy;
    };

/**
 * Shared grouping attributes. `groupBy` omitted / empty array means the whole
 * table is one sequence; `missingGroupPolicy` is required. A missing group key
 * under `missing` produces a missing value for the current feature — it must
 * not be folded into a single virtual group (design §6.1).
 */
export interface GroupingSpec {
  groupBy?: string[];
  missingGroupPolicy: "reject" | "missing";
}

/** Same-period candidate selection for yoy/mom. */
export interface MatchSpec extends GroupingSpec {
  aggregate: "sum" | "mean" | "max" | "min";
  onMultiple: "aggregate" | "reject";
}

export interface DurationTolerance {
  value: number;
  unit: CalendarUnit;
}

export type PeriodAlignment =
  | { alignment: "calendar_period" | "same_calendar_position" }
  | { alignment: "nearest"; nearestWithin: DurationTolerance };

export type DenominatorPolicy = {
  zero: "reject" | "missing";
  negative: "allow" | "reject";
};

/** Share denominator missing policy: missing participants are dropped ("skip"),
 * or the aggregate is reported missing when any participant is missing
 * ("propagate"). */
export type AggregateMissing = "skip" | "propagate";

// ------------------------------------------------------------------------------
// Transform / missing (design §5.8, §5.9)
// ------------------------------------------------------------------------------

export type TransformSpec =
  | { kind: "log1p"; onInvalid: "reject" | "missing" }
  | { kind: "clip"; min: number; max: number }
  | { kind: "standard"; mean: number; std: number }
  | { kind: "minmax"; min: number; max: number };

export type MissingSpec =
  | { kind: "fixed"; value: number }
  | { kind: "mean"; trainingMean: number };

// ------------------------------------------------------------------------------
// Continuous features (design §9.1 discriminant union)
// ------------------------------------------------------------------------------

/**
 * Common attributes carried by every continuous operator. `transform` and
 * `MissingSpec` live here instead of being repeated on each union member.
 *
 * Execution order (design §5.8): source parse -> operator calculation ->
 * MissingSpec fill -> transform -> a second MissingSpec pass for missing values
 * the transform itself produced (no iterative fill) -> InputBinding.
 */
interface ContinuousBase {
  /** Feature name; the matrix slot and the name an input binding consumes. */
  name: string;
  transform?: TransformSpec[];
  missing?: MissingSpec;
}

/**
 * One feature dependency (design §5.10). `column` reads a raw input-row cell;
 * `feature` reads an already-computed feature node in the dependency DAG.
 */
export type FeatureRef =
  | { kind: "column"; name: string }
  | { kind: "feature"; name: string };

/**
 * Dependencies for an implemented operator. Legacy `source` names raw columns
 * only; the `inputs` form carries explicit `column`/`feature` references. The two
 * are mutually exclusive (validated at load) and never auto-resolved across
 * namespaces.
 */
type FeatureDeps =
  | { source: string[]; inputs?: never }
  | { inputs: FeatureRef[]; source?: never };

// A single dependency: one raw column or one single-row feature node (batch
// operators consume exactly one source).
type SingleDeps = { source: [string] } | { inputs: [FeatureRef] };

export type ContinuousFeature =
  | ContinuousBase & FeatureDeps & { op: "raw"; unit?: string }
  | ContinuousBase & FeatureDeps & { op: "ratio"; denominator?: DenominatorPolicy }
  | ContinuousBase & FeatureDeps & { op: "difference" }
  | ContinuousBase & FeatureDeps & {
      op: "share";
      grouping: GroupingSpec;
      denominatorAggregate: "sum" | "mean" | "max" | "min";
      scope: "batch" | "prefix" | "history_and_self";
      aggregateMissing: AggregateMissing;
      denominator?: DenominatorPolicy;
    }
  | ContinuousBase & FeatureDeps & { op: "unit_price"; denominator?: DenominatorPolicy }
  | ContinuousBase & FeatureDeps & {
      op: "time_component";
      component:
        | "year"
        | "month"
        | "quarter"
        | "week"
        | "weekday"
        | "day_of_month"
        | "day_of_year"
        | "days_since";
      baseDate?: string;
    }
  | ContinuousBase & FeatureDeps & {
      op: "yoy";
      period: "year";
      alignment: PeriodAlignment;
      match: MatchSpec;
      missingPeriod: "missing" | "reject";
      aggregateMissing?: AggregateMissing;
      denominator?: DenominatorPolicy;
    }
  | ContinuousBase & FeatureDeps & {
      op: "mom";
      period: "month";
      alignment: PeriodAlignment;
      match: MatchSpec;
      missingPeriod: "missing" | "reject";
      aggregateMissing?: AggregateMissing;
      denominator?: DenominatorPolicy;
    }
  | ContinuousBase & SingleDeps & {
      op: "rolling_mean" | "rolling_min" | "rolling_max";
      grouping: GroupingSpec;
      window: WindowSpec;
    }
  | ContinuousBase & SingleDeps & {
      op: "rolling_std" | "rolling_variance";
      grouping: GroupingSpec;
      window: WindowSpec;
      varianceMode: "population" | "sample";
    }
  | ContinuousBase & SingleDeps & {
      op: "trend_slope";
      grouping: GroupingSpec;
      window: WindowSpec;
      slopeAxis: "index" | "time";
      timeUnit?: CalendarUnit;
    }
  | ContinuousBase & SingleDeps & {
      /** Positional lag (§16.4.1): the dependency value `lagSteps` positions back
       *  in the schema's time-ordered sequence, inside the same group. Rows before
       *  that position are missing and route through the feature `missing` spec;
       *  the operator closes over the sequence, so the streaming path rejects it. */
      op: "lag";
      lagSteps?: number;
      grouping?: GroupingSpec;
    }
  | ContinuousBase & SingleDeps & {
      op: "cumsum";
      grouping: GroupingSpec;
      reset: { period: "none" | "day" | "week" | "month" | "quarter" | "year" | "fiscal_year" };
      includeCurrent: boolean;
      missingBehavior: "skip_continue" | "propagate_missing";
      missing: MissingSpec;
    };

// ------------------------------------------------------------------------------
// Categorical features (design §9.1)
// ------------------------------------------------------------------------------

export interface CategoricalFeature {
  /** Feature name; the matrix slot and the name an input binding consumes. */
  name: string;
  /** Raw source column read from the input row; it is not written back as a feature key. */
  source: string;
  vocab?: string;
  /** Id for a value absent from the vocab; distinct from `missingId`. */
  unknownId: number;
  /** Id for a missing category cell; distinct from `unknownId`. */
  missingId: number;
}

// ------------------------------------------------------------------------------
// Input / output binding (design §8)
// ------------------------------------------------------------------------------

export type CastSpec =
  | { kind: "safe_widen" }
  | { kind: "float64_to_float32"; precisionLoss: "allow" };

// Output boundary dtypes: float passthrough plus schema-declared int8/uint8
// quantization. The output is decoded back to a float buffer before the
// activation / probability rules apply, so a plain integer output carries no
// usable regression / probability value here.
export type OutputDtype = "float32" | "float16" | "int8" | "uint8";

// Input boundary dtypes extend the output boundary with a plain integer index
// (int32 / int64) for category-id / lookup binding. The JS number carries the
// index; an int64 outside the safe-integer range (|x| ≤ 2^53-1) is rejected
// natively rather than truncated.
export type InputDtype = OutputDtype | "int32" | "int64";

export interface InputBindingSpec {
  name: string;
  dtype: InputDtype;
  /** `N` marks the dynamic batch axis; the remaining dimensions must match metadata. */
  shape: Array<string | number>;
  /** One scalar feature position per column; each entry names an output feature. */
  columns: string[];
  /** Quantization scale for int8/uint8; must be positive. Ignored for float dtypes. */
  scale?: number;
  /** Quantization zero-point for int8/uint8; range must match the dtype. */
  zeroPoint?: number;
  cast?: CastSpec;
}

export type OutputBindingSpec =
  | {
      task: "classification";
      name: string;
      dtype: OutputDtype;
      kind: "probabilities" | "logits";
      activation: "identity" | "softmax" | "sigmoid";
      classAxis: 1;
      labels: string[];
      positiveClassIndex?: number;
      scale?: number;
      zeroPoint?: number;
    }
  | {
      task: "regression";
      name: string;
      dtype: OutputDtype;
      kind: "regression";
      activation: "identity";
      scale?: number;
      zeroPoint?: number;
    }
  | {
      task: "forecasting";
      name: string;
      dtype: OutputDtype;
      kind: "regression";
      activation: "identity";
      /** Direct multi-step horizon H; the output is [N, H]. */
      horizon: number;
      scale?: number;
      zeroPoint?: number;
    };

// ------------------------------------------------------------------------------
// Calendar policy (design §5.6)
// ------------------------------------------------------------------------------

export interface CalendarSpec {
  timezone: string;
  // "ISO" uses the built-in ISO 8601 parser; any other value follows the §5.6
  // template dialect (YYYY/MM/DD/HH/mm/ss/SSS).
  dateFormat: string;
  timestampUnit: "second" | "millisecond";
  weekStartsOn: "monday" | "sunday";
  fiscalYearStartMonth: number;
  leapDayPolicy: "previous_day" | "omit";
  ambiguousTimePolicy: "reject";
  nonexistentTimePolicy: "reject";
}

// ------------------------------------------------------------------------------
// Schema and session config
// ------------------------------------------------------------------------------

export type TabularTask = "classification" | "regression" | "forecasting";

/**
 * Device capacity tier for the batch admission caps. The tier only selects a
 * static constant group; thresholds are back-derived offline against the on-device
 * baseline (design §11.4), never from a crash point. Omitted defaults to `mid`.
 */
export type MemoryTier = "low" | "mid" | "high";

export interface TabularSchema {
  task: TabularTask;
  /** Date/time column. Required for forecasting: window order follows this
   *  column's non-decreasing order; the engine does not re-sort the series. */
  timeColumn?: string;
  calendar?: CalendarSpec;
  sortBy?: string[];
  rowKey?: string;
  /** Forecasting (§16.4): history length L, prediction horizon H, window slide
   *  stride (default 1) and optional supervised target column. Required when
   *  task is "forecasting". The one-shot `history` option is rejected for this
   *  task; a multi-series table opts into `sequenceColumn` grouping instead. */
  windowLength?: number;
  horizon?: number;
  stride?: number;
  target?: string;
  /** §16.4.2 `"engine"` (default) derives overlapping windows from one ordered
   *  series; `"passthrough"` takes rows already laid out as consecutive
   *  non-overlapping blocks of `windowLength` and requires `stride` 1. */
  windowing?: "engine" | "passthrough";
  /** §16.4.3 `"sequence"` (default) binds rank-3 `[N, L, F]`; `"flattened"`
   *  binds rank-2 `[N, L*F]` for models that flatten the window themselves, with
   *  the binding `shape` width declared as `windowLength * columns.length`.
   *  §16.4.7 `"perStep"` binds rank-2 `[N*L, F]` for step models (one row per
   *  time step); the engine reduces the L steps of each window and returns
   *  `[N, H]`. Requires a dynamic batch axis and a direct (non-recursive) mode. */
  inputLayout?: "sequence" | "flattened" | "perStep";
  /** §16.4.7 (perStep only) how the L step rows of one window collapse into one
   *  horizon row: `"last"` (default) takes the final step, `"mean"` / `"sum"` /
   *  `"max"` reduce over all L steps. */
  stepAggregation?: "last" | "mean" | "sum" | "max";
  /** §16.4.4 `"direct"` (default) runs all H steps in one forward; `"recursive"`
   *  feeds each produced step back into `feedbackColumn` and re-derives the
   *  features for the next step, consuming `futureRows` per horizon step. */
  multiStep?: "direct" | "recursive";
  /** §16.4.6 raw column carrying the series id. Windows stay inside one series
   *  and each prediction carries that id in `sequenceId`.
   *
   *  §16.4.13 the value is a label, not a measurement: every row of a grouped
   *  call must hold a non-empty string. `number`, `boolean` and `null` are
   *  rejected instead of being formatted into the key space (`1.0000001` and
   *  `1.0000002` would collapse, `"true"` and `true` would share a key), and an
   *  empty string is rejected too. A cell that is present but holds a
   *  non-string value rejects as `BATCH_VALIDATION_FAILED`; a row where the
   *  column is missing entirely (no cell, or `null`) rejects as `FEATURE_INVALID`. */
  sequenceColumn?: string;
  /** §16.4.5 (recursive only) columns whose horizon values the caller supplies.
   *  Every raw column a binding reads must be the feedback column, the time
   *  column, the sequence column or listed here; load rejects anything else. */
  knownFutureColumns?: string[];
  /** §16.4.4 (recursive only) raw column that receives each produced step. */
  feedbackColumn?: string;
  features: { continuous: ContinuousFeature[]; categorical: CategoricalFeature[] };
  inputs: InputBindingSpec[];
  output: OutputBindingSpec;
}

/**
 * Where an external schema source comes from. `path` and `bytes` are mutually
 * exclusive; exactly one must be supplied. Either way the bytes still have to
 * match the manifest's recorded schemaSha256 before use — the source is a
 * verified copy, not an override (design §5.2 / §14.1).
 */
export interface SchemaSource {
  /** Filesystem / bundle schema source. Mutually exclusive with `bytes`. */
  path?: ModelPath;
  /** In-memory schema JSON bytes. Mutually exclusive with `path`. */
  bytes?: ArrayBuffer;
}

export interface TabularConfig {
  /** Model package root (manifest / schema / vocab / model resolve under it). */
  modelPackage: ModelPath;
  /**
   * Shorthand EP preference, forwarded to core; omitted defaults to CPU.
   *
   * A dynamic-batch model (the usual schema shape) is refused with
   * `PROVIDER_REQUIRES_STATIC_BATCH` when the provider is XNNPACK: that EP
   * resolves a symbolic extent to 1 when it builds its subgraph, so a fused
   * Gemm returns one row for an N-row batch (design §16.4.12). Declare a
   * static-batch schema or use another provider.
   */
  provider?: string;
  /** Key/value options for the EP named by `provider`, forwarded to core. */
  providerOptions?: Record<string, string>;
  /**
   * Optional prefix for the ONNX Runtime profiling trace file. Set only to
   * collect node-level execution evidence; omitted keeps profiling off. A
   * relative name is joined under the native-provided writable directory; an
   * absolute path passes through unchanged. The JS layer never supplies a cache
   * root.
   */
  profilingFilePrefix?: string;
  /** External schema override; may resolve to a file path or in-memory bytes. */
  schemaSource?: SchemaSource;
  /**
   * Capacity tier selecting the static admission-cap group. Omitted defaults to
   * `mid`. Row / byte caps are placeholders pending the on-device baseline
   * (§11.4); the streaming group-entry cap is already back-derived from the
   * 2026-12-31 measured resident cost (`low`/`mid` 250k, `high` 500k).
   */
  memoryTier?: MemoryTier;
}

export interface ClassificationPrediction {
  task: "classification";
  label: string;
  classIndex: number;
  probabilities: number[];
}

export interface RegressionPrediction {
  task: "regression";
  value: number;
}

/** Forecasting direct multi-step prediction: one H-step vector per window, in
 *  window order (§16.4). */
export interface ForecastingPrediction {
  task: "forecasting";
  values: number[];
  /** Series id of the window (§16.4.6); present only when the schema declares
   *  `sequenceColumn`. */
  sequenceId?: string;
}

export type TabularPrediction = ClassificationPrediction | RegressionPrediction | ForecastingPrediction;

export interface PredictOptions {
  /** Explicit history rows for row-per-sample tasks only. Rejected when the
   *  schema task is "forecasting": that task consumes the complete ordered
   *  series in `rows` and does not extend its window from history. P0 keeps no
   *  cross-call state. */
  history?: Record<string, CellValue[]>;
}

/** §16.4.4 horizon context for `forecast()`. */
export interface ForecastOptions {
  /** One row per horizon step carrying the `knownFutureColumns` (and the time /
   *  sequence columns). Required by a `multiStep: "recursive"` schema and
   *  rejected by a direct one, which never reads past the window. */
  futureRows?: Record<string, CellValue[]>;
}

/**
 * Stage timings of the most recent `predict`, in milliseconds. Null before the
 * first successful run. This is a lightweight attribution outlet, not a
 * profiler: `boundaryMs` covers the native row conversion after the Nitro
 * boundary unpacks the JS array; framework-level argument marshaling itself is
 * not measured.
 *
 * The `*RssBytes` fields are observation-only process-wide RSS deltas
 * (`rssAfter - rssBefore`) per engine stage. They may be negative, are a
 * process-wide net change rather than a per-stage allocation, and are a
 * different unit from the external `dumpsys meminfo` PSS / HeapAlloc baseline.
 * They are zero when the platform cannot read RSS.
 */
export interface RunTiming {
  /** Native row conversion after the Nitro boundary unpacks the JS array. */
  boundaryMs: number;
  /** FeatureEngine computation. */
  featureMs: number;
  /** Dense input tensor construction. */
  tensorMs: number;
  /** ORT session run. */
  runMs: number;
  /** Sum of the measured boundary, feature, tensor and run stages. Output
   *  parsing, result-object conversion and Nitro marshaling are not included. */
  totalMs: number;
  /** RSS net delta over the feature stage, bytes. */
  featureRssBytes: number;
  /** RSS net delta over the tensor stage, bytes. */
  tensorRssBytes: number;
  /** RSS net delta over the run stage, bytes. */
  runRssBytes: number;
}

/**
 * On-device process memory snapshot, observation-only. This is a process-wide
 * resident reading (Android `/proc/self/status` VmRSS; iOS mach `resident_size`).
 * It is NOT the `dumpsys meminfo` PSS / HeapAlloc benchmark baseline and must
 * not be mixed with the external benchmark numbers.
 */
export interface ProcessMemoryInfo {
  /** Resident set size in bytes; 0 when unavailable. */
  rssBytes: number;
  /** Where the reading came from: `"proc-status"`, `"mach"`, or `"unavailable"`. */
  source: string;
  /** False when the platform could not provide a resident reading. */
  available: boolean;
}

/**
 * Resident-memory observation for the loaded category vocab maps. The `*Bytes`
 * fields are a fixed-coefficient **structural estimate**, NOT a conservative
 * upper bound on actual resident memory: the fixed key billing length can be
 * shorter than the real key, and bucket arrays, rehash spare capacity, allocator
 * metadata and arena retention are not counted. The estimate can under-count,
 * so actual resident bytes may be higher. The `entryCount` / `bucketCount` /
 * `keyBytesActual` fields are measured facts read from the live map, kept so the
 * estimate coefficient can later be back-fitted against on-device RSS/PSS.
 *
 * On internal overflow the byte fields fall back to a size_t sentinel (`2^64-1`
 * on 64-bit); after conversion to a JS number this is NOT a precise byte count —
 * treat it as "overflow / unavailable", not a real size.
 */
export interface VocabResidentEstimate {
  // ── Measured facts ──
  /** Number of vocabulary entries. */
  entryCount: number;
  /** Current number of hash buckets. */
  bucketCount: number;
  /** Total UTF-8 bytes of all category keys. */
  keyBytesActual: number;
  // ── Fixed-coefficient structural estimate (not an upper bound) ──
  /** Hash node amortization + int value overhead, bytes. */
  entryBytes: number;
  /** Key bytes billed at the fixed per-entry key length, bytes. */
  keyBytesEstimated: number;
  /** entryBytes + keyBytesEstimated. */
  totalBytes: number;
}

/**
 * Resident-memory observation for the streaming cross-chunk state. Reflects the
 * current distinct group cardinality; all facts are zero before the first
 * `processChunk` / `runStream`. The `*Bytes` fields are a fixed-coefficient
 **structural estimate**, NOT a conservative upper bound: the fixed key billing
 * length can be shorter than the real key, and bucket arrays, rehash spare
 * capacity, allocator metadata, arena retention, and the rolling deque's
 * block/map allocation and unused block capacity are not counted. Actual
 * resident bytes may be higher. The `*Entries` / `*Buckets` / `rollingSamples` /
 * `keyBytesActual` fields are measured facts from the live state, kept for
 * coefficient back-fitting against on-device RSS/PSS.
 *
 * On internal overflow the byte fields fall back to a size_t sentinel; after
 * conversion to a JS number this is NOT a precise byte count — treat it as
 * "overflow / unavailable".
 */
export interface StreamResidentEstimate {
  // ── Measured facts ──
  /** Number of features holding stream state. */
  featureCount: number;
  /** cumsum group entries. */
  cumsumEntries: number;
  /** cumsum hash buckets. */
  cumsumBuckets: number;
  /** rolling group entries. */
  rollingEntries: number;
  /** rolling hash buckets. */
  rollingBuckets: number;
  /** prefix-share group entries. */
  prefixEntries: number;
  /** prefix-share hash buckets. */
  prefixBuckets: number;
  /** Retained rolling samples across all groups. */
  rollingSamples: number;
  /** Total serialized grouping-key bytes across all maps. */
  keyBytesActual: number;
  /** Live forecast sequence streams (§16.4.11); 1..N when a grouped forecasting schema is streamed, 0 otherwise. */
  sequenceStreams: number;
  /** Retained resolved feature-row payload across all sequence streams, bytes (measured). */
  featureRowBytes: number;
  // ── Fixed-coefficient structural estimate (not an upper bound) ──
  /** Feature-name map keys + state objects, bytes. */
  featureMapBytes: number;
  /** cumsum group entries, bytes. */
  cumsumBytes: number;
  /** rolling group entries plus retained sample payload, bytes. */
  rollingBytes: number;
  /** prefix-share group entries, bytes. */
  prefixBytes: number;
  /** Sum of the four resident maps plus `featureRowBytes`, bytes. */
  totalBytes: number;
}

/**
 * Node-level placement verdict for one requested EP, inferred from the ORT
 * profiling trace. Mirrors the core `EpExecutionState` values as stable strings.
 * `cpu-only`/`ep-only`/`mixed` require every node to be attributed and the
 * partition to match that case; another non-CPU EP or an unattributed node falls
 * back to `operator-assignment-not-verified`.
 */
export type EvidenceState =
  | "cpu-only"
  | "ep-only"
  | "mixed"
  // reserved: not produced by the current build.
  | "unsupported"
  // reserved: not produced by the current build.
  | "execution-failed"
  | "operator-assignment-not-verified"
  | "not-collected";

/** Per-EP node-level execution evidence reported by `executionEvidence()`. */
export interface ExecutionEvidence {
  /** Canonical ONNX Runtime provider name, e.g. `"CoreMLExecutionProvider"`. */
  provider: string;
  /** Classified placement state for this provider. */
  state: EvidenceState;
  /** Node events in the trace, including nodes with no usable provider. 0 when no evidence was collected. */
  totalNodes: number;
  /** Nodes attributed to a specific provider (totalNodes minus unattributed nodes). 0 when no evidence was collected. */
  attributedNodes: number;
  /** Why the evidence is unavailable; empty when the state is a successful placement. */
  reason: string;
}

/**
 * One model package, one owner. State machine per design §9.2:
 * Created -> Loading -> Loaded -> Unloaded; a failed load returns to Created
 * only after its resources are cleaned up.
 */
export interface TabularSession extends HybridObject<TabularPlatforms> {
  load(config: TabularConfig): Promise<void>;
  /**
   * Run one-shot inference. For forecasting the caller passes one complete
   * ordered series (or a multi-series table when `sequenceColumn` is declared):
   * rows must be non-decreasing on `timeColumn` per series, `options.history` is
   * rejected, and a recursive schema additionally needs `forecast()` to carry
   * `futureRows`.
   */
  predict(rows: Record<string, CellValue[]>, options?: PredictOptions): Promise<TabularPrediction[]>;
  /**
   * §16.4 dedicated forecasting entry: same admission as `predict`, but the
   * schema must be forecasting and `options.futureRows` carries the horizon
   * covariates a `multiStep: "recursive"` schema needs. A non-forecasting schema
   * is rejected with CONFIG_INVALID.
   */
  forecast(rows: Record<string, CellValue[]>, options?: ForecastOptions): Promise<ForecastingPrediction[]>;
  /**
   * §16.2 streaming counterpart of `predict`. Feeds one chunk in arrival order;
   * the bounded incremental aggregates (rows-kind rolling, cumsum, prefix share)
   * are carried across chunks in the session. A schema with a batch-closure or
   * an unported feature rejects on the first chunk.
   *
   * The explicit `history` option of the one-shot path does not apply here: the
   * carried state is the streaming cursor itself. Call `resetStream()` to drop
   * the carried state and start cold.
   *
   * §16.4.9 forecasting on the same path: a forecasting schema returns
   * `ForecastingPrediction` and only emits a window once the chunk feed has
   * closed it, so the returned length varies per chunk (0..stride-spaced
   * windows) and the concatenation over all chunks equals the one-shot
   * `forecast()` result for the same series.
   *
   * Two feature passes are possible, chosen by the schema:
   * - incremental (default, `forecastStreamLookback() == 0`): every per-row
   *   feature is evaluated once by the streaming feature engine and the resolved
   *   rows are carried, so `cumsum`, `rolling_*` (rows kind) and prefix `share`
   *   continue from their running state across chunks; only the rows the next
   *   window reaches are retained.
   * - tail recompute (`lagSteps` / window size > 0): a bounded raw tail is kept
   *   and the window features are rebuilt over it on each chunk, because `lag`
   *   reads positions before the window start.
   *
   * A `sequenceColumn` schema streams one cursor per series (§16.4.11): the chunk
   * is split by series ID, each series keeps its own window cursor, feature
   * state and time-ordinal check, and every emitted prediction carries its
   * `sequenceId`. Series may interleave freely across chunks as long as each
   * series stays time-ordered; at most `kMaxForecastStreamSequences` (256) series
   * may be live at once, and a new series beyond that rejects with BATCH_TOO_LARGE
   * instead of evicting a cursor.
   *
   * Schemas whose features or layout span the period / batch / time axis reject
   * on the first chunk with CONFIG_INVALID:
   * `inputLayout: "perStep"`, `multiStep: "recursive"`, `multiStep: "direct"` with
   * static batch, `yoy` / `mom`, batch-scope `share`, `trend_slope`, duration
   * windowing, and `lag` mixed with `cumsum` / prefix `share` (neither pass can
   * rebuild a series-start aggregate while also stepping back positions).
   * Arrival order must keep the `timeColumn` non-decreasing, and a tail-recompute
   * lookback must fit in `kMaxForecastStreamLookback` (4096) rows.
   */
  processChunk(rows: Record<string, CellValue[]>): Promise<TabularPrediction[]>;
  /**
   * §16.2 pull-based streaming run. The native worker repeatedly awaits
   * `nextRow` for one source row; once `chunkSize` rows accumulate (or the
   * source resolves `null`), the chunk runs one forward and its predictions are
   * handed to `onChunk`. The promise resolves after the source is exhausted.
   *
   * `nextRow` returns a Promise so the worker can await the row on the JS
   * thread; a bare void callback is fire-and-forget and cannot hand a value
   * back. The carried streaming state is the same as `processChunk`; call
   * `resetStream()` to drop it.
   */
  runStream(
    nextRow: () => Promise<Record<string, CellValue> | null>,
    chunkSize: number,
    onChunk: (predictions: TabularPrediction[]) => void,
  ): Promise<void>;
  /** Drops all carried streaming state; the next chunk starts cold. */
  resetStream(): Promise<void>;
  unload(): Promise<void>;
  /** Stage timings of the most recent `predict`; null before the first run. */
  lastRunTiming(): RunTiming | null;
  /**
   * Process-wide resident memory snapshot, independent of any loaded model and
   * of the most recent `predict`. Observation-only; the resident reading is a
   * different unit than the external `dumpsys meminfo` PSS baseline.
   */
  processMemory(): ProcessMemoryInfo;
  /**
   * Resident-memory observation for the loaded category vocab maps. The byte
   * fields are a fixed-coefficient structural estimate (not an upper bound);
   * measured entry/bucket/key facts are included for later coefficient
   * back-fitting. Bucket arrays, arena retention and fragmentation are not
   * counted.
   */
  vocabResidentEstimate(): VocabResidentEstimate;
  /**
   * Resident-memory observation for the carried streaming state. Zero before
   * the first `processChunk` / `runStream`; otherwise it reflects the current
   * distinct group cardinality, and on a streaming forecasting schema the live
   * sequence streams (`sequenceStreams`) with their carried feature rows
   * (`featureRowBytes`). Byte fields are a structural estimate (not an upper
   * bound); measured facts are included for back-fitting. Bucket arrays, arena
   * retention, deque block capacity and the per-stream column name/index tables
   * are not counted.
   */
  streamResidentEstimate(): StreamResidentEstimate;
  /**
   * Execution providers the loaded session attributes to its model inputs and
   * outputs (core `SessionGetEpDeviceForInputs/Outputs`). Empty before `load()`
   * or when ONNX Runtime exposes no device.
   *
   * Evidence, not a node-level partition report: an EP appearing on an endpoint
   * does not prove the internal nodes ran on it, and an intermediate partition
   * is not attributed. Compare with the factory `listProviders()`, which probes
   * device capability and carries no per-model attribution.
   */
  activeProviders(): string[];

  /**
   * Node-level execution evidence per requested EP. Ends profiling first (idempotent),
   * then reads the trace back. Entries are `not-collected` when profiling was disabled
   * or has not finished; a readback/parse failure reports `operator-assignment-not-verified`
   * with the reason in `reason`. This is distinct from `activeProviders()`, which only
   * carries input/output endpoint attribution.
   */
  executionEvidence(): ExecutionEvidence[];
}

/**
 * Execution providers the current runtime + device report as available right
 * now (core `listProviders`, filtered to `available`). Names are the canonical
 * ONNX Runtime provider names. This is a capability probe only: it does not
 * prove a given model places its nodes on that provider, and an unavailable
 * provider still falls back to CPU when `provider` is passed.
 */
export interface OnnxTabular extends HybridObject<TabularPlatforms> {
  /** A session that owns its loaded model package, schema and label table. */
  createSession(): TabularSession;
  /** Native library version. */
  readonly version: string;
  /** Canonical names of the execution providers available on this device. */
  listProviders(): string[];
}
