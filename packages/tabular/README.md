# @react-native-nitro-onnx/tabular

On-device structured-data prediction: schema-driven feature binding and
classification / regression over ONNX TreeEnsemble / MLP models, built on
`@react-native-nitro-onnx/core`.

> Status: M3. The package loader, manifest/hash/path safety, metadata cross-check,
> input/output binding and labels validation are landed; the C++ session and binder
> follow the contract in `dev/tabular-design.md`. The feature-calculation layer
> covers single-row operators (`raw`, `difference`, `ratio`, `unit_price`), the transform
> pipeline, categorical vocab encoding, `time_component`, `share` (batch /
> prefix / history_and_self scopes), `rows` and `duration` rolling windows with
> `rolling_mean` / `rolling_min` / `rolling_max` / `rolling_std` /
> `rolling_variance`, ordered and period-reset `cumsum`, `trend_slope` index and
> time axes, `yoy` / `mom` period growth with `calendar_period` /
> `same_calendar_position` / `nearest` alignment, time-ordered history
> filtering, and explicit history rows as batch candidates with `rowKey`
> repeat validation. M3 adds the output-parsing pure-logic core with shape/width/
> overflow validation, the spreadsheet read → predict → write-back orchestration,
> a scale baseline on the lowest-end target device (4- and 32-column fixtures,
> native four-segment timing via `lastRunTiming()`), a fail-closed batch-size
> safeguard placeholder (input + result upper-bound estimate), a read-only
> `listProviders()` device EP probe, a per-session `activeProviders()`
> IO-endpoint attribution outlet, and an observation-only `processMemory()`
> resident snapshot. Remaining deferred options are listed under
> [boundary](#boundary).

## Install

```sh
yarn add @react-native-nitro-onnx/tabular
```

The package pulls `@react-native-nitro-onnx/core` and the platform ONNX Runtime
runtimes. Autolinking does not follow transitive dependencies, so the runtime
modules are present through this package's dependencies.

## Usage

The model package directory contains the ONNX model, its schema and a manifest
recording the per-file SHA-256 hashes:

```
models/credit-default/
├── model.onnx        # model weights (or the name recorded in manifest.json)
├── schema.json      # task, features, input/output bindings
├── manifest.json    # schemaRevision + schema/model/asset sha256
└── vocab/           # optional categorical vocabularies
```

```ts
import { getOnnxTabular } from "@react-native-nitro-onnx/tabular";

const tabular = getOnnxTabular();
const session = tabular.createSession();

await session.load({
  modelPackage: { path: "models/credit-default", base: "absolute" },
});

// Numeric scalars (or strict numeric strings) feed the continuous features; a
// categorical column carries the category label string. Booleans and non-numeric
// strings on a numeric column are rejected.
const predictions = await session.predict([
  { age: 42, income: 8.4, debt: 1.1, credit: 0.6 },
]);

console.log(predictions[0]); // { task: "classification", label: "…", classIndex: 1, probabilities: [0.2, 0.8] }

await session.unload();
```

## Contract

- **Schema** (`TabularSchema`): task, features, input bindings, output binding.
  The TS spec (`src/specs/OnnxTabular.nitro.ts`) carries the full M1+M2 contract;
  the native reader accepts the subset listed under [boundary](#boundary).
- **Model package**: `model.onnx`, `schema.json`, `manifest.json` (revision,
  hashes, `usesFutureRows`), optional `vocab/`.
- **Errors**: coded `TabularError`; an empty batch rejects as `BATCH_EMPTY`,
  and a batch above the placeholder row ceiling or the placeholder cross-binding
  input element/byte total rejects as `BATCH_TOO_LARGE`. The ceilings are
  fail-closed placeholders pending real-device scale baselines, not a capacity
  or memory commitment. The row ceiling counts rows only and does not reflect
  feature width; the input total estimates dense input tensor bytes across
  bindings (memory-budget part ①) and the result upper bound estimates native
  result doubles by output width (part ④); it does not cover the remaining
  FeatureEngine intermediates (group maps, strings) or ORT scratch (part ②/③).
  A separate observation-only fixed-slot upper bound (`estimateFixedFeatureBytes`)
  does not enforce admission. `memoryTier` sizes the streaming group-entry ceiling
  and the part-③ ceiling: group entries `low` 250k (low-tier device baseline),
  `mid` 250k carried over from `low` as a conservative stand-in with no independent
  device calibration, `high` 500k (high-memory device baseline); part-③ activation
  estimate `low`/`mid` 96 MiB, `high` 128 MiB — a provisional policy derived from
  the measured activation cross-checks, not a calibrated per-device budget. The
  row, element and result ceilings plus the part-③ lump-sum headroom stay
  placeholders, so none of this is a complete production memory-safety guarantee.
  A package manifest may carry an optional `part3Estimate` — the model-level
  activation estimate produced at packaging time by
  `dev/tabular-tools/scratch_estimate.py` — and the gate then charges
  `fixedBytes + bytesPerRow × effectiveRows` against that ceiling. It is the ONNX
  graph's live-intermediate-tensor peak, **not** an ORT run-memory upper bound
  (kernel scratch, EP workspace, the thread pool and session-resident weights stay
  outside it). A manifest without the field keeps the previous behaviour: absent
  means unknown, not zero, and is not a passed full memory budget. Feature/contract failures return
  a `BATCH_VALIDATION_FAILED` envelope with a `cause` reused from the top-level
  code set, plus optional `rowIndex` (original rows index), `feature` and
  `source` (`rows`/`history`) parsed from the packed prefix.
- **Provider outlets**: `factory.listProviders()` probes the current device /
  runtime and returns the canonical ORT names of providers reported available;
  `session.activeProviders()` returns the loaded model's IO-endpoint attribution
  from ONNX Runtime. Both are evidence only: an endpoint appearing on an EP does
  not prove the internal nodes ran on it, and there is no node-level partition
  report in the ORT C API. `activeProviders()` is empty before `load()` or when
  ORT exposes no device for the session.
- **Memory outlet**: `session.processMemory()` returns an observation-only
  process-wide resident snapshot (`ProcessMemoryInfo { rssBytes, source, available }`):
  Apple reads `mach_task_basic_info` `resident_size`, Linux/Android reads
  `/proc/self/status` VmRSS, and unavailable sources report `available=false`.
  This is an instantaneous RSS reading, a separate unit from the external
  `dumpsys meminfo` PSS / HeapAlloc baseline; the two are not mixed.
- **Stage RSS deltas**: `lastRunTiming()` also carries `featureRssBytes`,
  `tensorRssBytes`, `runRssBytes` — the process-wide RSS net change
  (`after - before`) over the feature / tensor / run stages. Observation-only,
  may be negative, a process-wide net change rather than a per-stage allocation,
  and a separate unit from the external `dumpsys meminfo` baseline. All three
  are zero when RSS cannot be read; the boundary stage has no RSS delta.
- **Table IO boundary**: this package does not open, read, or write spreadsheet
  files. `predict` consumes a `TabularBatch` (`Record<string, CellValue[]>`,
  keys are source-column names, each mapping to its row-ordered cell vector;
  `CellValue = string | number | boolean | null`) and returns
  `TabularPrediction[]` in input-row order — classification carries
  `label` / `classIndex` / `probabilities`, regression carries `value`. A
  separate spreadsheet IO package maps worksheet rows to these records and
  writes predictions back; only the JS row-record contract crosses this boundary.

## Development

```sh
npm run typecheck    # TS type check
npm run test:errors  # error-code wire mapping (node:test)
npm run test:parser  # host-side C++ regression for parser/manifest/contract/
                     # path/containment/materialized-dir/state-machine rejections
```

The `test:parser` binary compiles the pure-logic C++ TUs against the core headers
and does not link ONNX Runtime. Tensor / numeric binder paths depend on the ORT
implementation and are verified through the Android / iOS end-to-end harness.

**Verification status**

- **Host regression** (`test:parser`): parser/manifest/contract rejections, the
  feature-engine numeric logic (single-row, share, rolling, cumsum, trend, period
  operators), and the output-reader pure logic (rank/batch/dtype/finite/`[0,1]`/
  probability-sum/label mapping, both positive and rejection paths) are covered by
  C++ checks; this layer does not link ORT, so a green host run is not a
  real-model end-to-end pass.
- **End-to-end harness** (iOS simulator + Android device): tensor construction,
  activation, probability/range validation and batch consistency. Derived-operator
  Identity fixtures cover single-row arithmetic, transform pipelines, share
  batch/prefix/history-and-self, rolling mean/min/max/variance/std (population
  and sample modes), duration windows, cumsum (none, month/week/fiscal-year
  reset, grouped), mom/yoy/nearest/same-position alignment (including grouped
  yoy/mom and grouped nearest), the time- and index-axis trend, grouped rolling
  means and explicit history rows; each on-device value is compared against the
  host reference on both ends. Real-model fixtures run the clf / clf_multi
  (cont + cat multi-binding) / reg / reg_mlp / wide_reg ONNX models over an
  8-row batch; classification label index / probability vector and regression
  value are matched row-for-row against the spike reference, with batch order
  aligned to the input rows.
- **Contract reserved**: fields enumerated in the schema but rejected at load
  are listed under Boundary → Deferred / Later slices.

## Boundary

**Implemented**

- Package resolution, manifest parse, raw-byte SHA-256 verification and path
  containment checks.
- Model metadata cross-check (names, dtype, rank, fixed feature/output widths,
  batch axis). The batch axis accepts `-1` (dynamic) or a static extent of `1`
  (per-row); any other static extent is rejected at load. A static batch of 1
  pairs with a static output of 1, and the run-time row count must equal the
  fixed batch. The output batch axis matches the resolved input batch contract.
- Input binding encodes to the schema-declared boundary dtype (default dense
  FP32; float16/int8/uint8 static slice, see §Quantized below); output activation
  (softmax / sigmoid / identity) and probability range / sum validation
  (multiclass probability sum within `1e-2` of 1; no silent renormalization);
  label mapping.
- Basic single-row features (`FeatureEngine`):
  - `difference` `[left, right]`, `ratio` `[numerator, denominator]`,
    `unit_price` `[amount, quantity]`.
  - Divisor policy: `denominator.zero` (`reject` / `missing`) and
    `denominator.negative` (`reject` / `allow`). A reject-policy hit throws the
    whole batch; a `missing` hit routes to feature-level fill.
  - Feature-level missing fill: `missing.kind` `fixed` (`value`) or `mean`
    (`trainingMean`). A feature still missing after fill is rejected at binding.
  - Cell parsing: `null`, empty and whitespace-only strings are missing; numbers
    pass through; strict numeric strings parse; booleans and non-numeric strings
    are a type mismatch (never coerced).
  - Ordered transform pipeline (`transform[]`, array order preserved):
    `log1p` (`onInvalid`: `reject` / `missing`), `clip` (`min`, `max`),
    `standard` (`mean`, `std`), `minmax` (`min`, `max`). Load-time rejects:
    `standard.std == 0`, `minmax.max == min`, `clip.min > max`. A transform
    that produces a missing value routes to the same `MissingSpec` once more.
  - Categorical encoding: a `categorical` feature binds a source string column to
    a verified vocab asset `{"values": [...]}`; the array index is the category
    id. An unknown string routes to `unknownId`, a null/blank cell to
    `missingId`; the two ids must differ. A non-string cell is a type mismatch.
    The matrix slot is keyed by the feature name only; a binding `columns` list
    names the output features it consumes, never the raw source column.
  - Feature dependency DAG: a feature may depend on other computed nodes through
    `inputs: [{ "kind": "column" | "feature", "name": ... }]`. `column` reads a
    raw row cell; `feature` reads an earlier computed node. The schema is
    validated as a DAG at load — dangling reference, self reference, duplicate
    dependency, and a cycle (the cycle path is reported) are rejected — and
    single-row nodes run in a topological order; the binding still consumes
    feature names only. A `feature` dependency may reference a single-row node
    only: batch-scope outputs (share / rolling / cumsum / trend_slope / yoy /
    mom) are not visible to other nodes, and a continuous feature cannot
    reference a categorical node; both shapes fail with
    `FEATURE_DEPENDENCY_UNSUPPORTED`. Legacy `source: [...]` (raw columns) stays
    supported and is mutually exclusive with `inputs`.
  - `time_component`: resolves a date column to a calendar component — `year`,
    `month`, `quarter`, ISO `week`, `weekday`, `day_of_month`, `day_of_year`, or
    `days_since` against an ISO `baseDate`. Accepted inputs: `YYYY-MM-DD` civil
    dates, epoch timestamps (`timestampUnit` second/millisecond), and offset /
    offset-less ISO datetimes; absolute instants resolve to the local civil date
    under the configured calendar timezone. An unparseable cell is rejected as
    `INVALID_TIME`.
  - `share`: `x / aggregate(group)`, grouped by `groupBy` (omitted = whole
    batch); `denominatorAggregate` is `sum | mean | max | min`.
    `aggregateMissing` is `skip` (missing participants are dropped) or
    `propagate` (a missing participant reports the group aggregate as missing).
    `scope` is `batch` (whole group), `prefix` (same-group records up to and
    including the current row, time-ordered), or `history_and_self` (eligible
    history plus the current row only).
  - Rolling windows: `rolling_mean`, `rolling_min`, `rolling_max`,
    `rolling_std`, `rolling_variance`. The `rows` kind keeps N records; the
    `duration` kind keeps records inside a trailing calendar interval
    (`value` + `unit: day | week | month | year`, `direction: trailing`,
    `closed: right | left | both`). `includeCurrent` and `minPeriods` are
    honored, and insufficient windows route to the `insufficient` policy
    (`missing` / `reject`). `rolling_variance` / `rolling_std` take
    `varianceMode` `population` (divide by n) or `sample` (divide by n−1).
  - `cumsum`: ordered cumulative sum within `grouping`, `includeCurrent`, and
    `missingBehavior` `skip_continue` / `propagate_missing`; a `missing` spec
    is required. `reset.period` may be `none`, `day`, `week`, `month`,
    `quarter`, `year`, or `fiscal_year` (the running sum clears at the period
    boundary; `week` follows `weekStartsOn`, `fiscal_year` follows
    `fiscalYearStartMonth`).
  - `trend_slope`: least-squares slope. The `index` axis uses the row position;
    the `time` axis uses calendar distance (`timeUnit: day | week | month |
    year`) and requires a `timeColumn`.
  - `yoy` / `mom`: period-aligned growth `(current − reference) / reference`
    over this batch's rows. The reference is the same-group record in the prior
    calendar year (yoy) or month (mom), aggregated by `match.aggregate`
    (`sum | mean | max | min`); `onMultiple` is `aggregate | reject`. Alignment
    is `calendar_period` (prior period), `same_calendar_position` (same
    intra-period position, clamped to the prior period's last day; leap day maps
    to the previous day), or `nearest` (closest past record within
    `nearestWithin`). A missing prior-period reference follows `missingPeriod`
    (`missing` / `reject`); the divisor policy applies to the reference.
    `aggregateMissing` (`skip` default | `propagate`) governs a missing matched
    participant: `skip` drops it from the reference aggregate, `propagate` marks
    the reference missing; a propagated/fully-dropped reference routes to
    missing and does not trigger a `missingPeriod: reject`.
  - History context: explicit `history` rows are prepended to the batch and
    participate as share / window / cumsum / period candidates; time-ordered
    features sort by `timeColumn` → `sortBy` → stable input order, and a target
    row only uses history candidates no later than its own timestamp. Feature
    rows are returned for `rows` only. When a schema declares `rowKey`,
    duplicate keys inside `history` and keys shared between `history` and `rows`
    are rejected as `DUPLICATE_ROW_KEY`; repeats inside `rows` are allowed.
    Without a `rowKey` no de-duplication is applied.

**Deferred (load-time rejection)**

- `nearest` two-sided (future-row) matching stays closed unless the manifest
  declares `usesFutureRows: true`; the default past-only match excludes later
  candidates.
- The manifest `usesFutureRows: true` fails at load when the schema has neither
  a `batch` share nor a `nearest` alignment (no future-row mechanism); a
  `nearest` alignment legitimately accounts for the two-sided flag.
- A `raw` feature binds to exactly one dependency; there is no alias layer, so
  the feature `name` must equal its column name (legacy `source`, or a
  `kind: "column"` `inputs` entry). A multi-source raw feature or a renamed
  alias fails at load with `CONFIG_INVALID`.
- Unsupported operators or extra fields fail with `TRANSFORM_INVALID` /
  `CONFIG_INVALID` instead of being silently ignored.

**Later slices**

- Real-rule DST ambiguity / nonexistent-time detection. The reverse-lookup
  provider interface, unified `parseDateInput`, and the frozen `dateFormat`
  template dialect are landed; an embedded fixed-version IANA tzdb subset
  (snapshot `2026f`) is compiled into the shared neutral layer and consumed by
  both ends, with host tests against `zoneinfo` calibration and two-end
  simulator/device consistency. A zone outside the subset fails at package load
  as `TIMEZONE_UNSUPPORTED` (separate from ambiguous/nonexistent
  `INVALID_TIME`); it never silently falls back to UTC.

  The TZif reader is a restricted subset, not a generic parser: the POSIX
  footer supports alphabetic std/dst abbreviations, `h[:mm]` offsets, an
  optional daylight offset defaulting to std +1h, and `Mm.w.d` transition
  rules (both hemispheres). `Jn`/day-of-year rules, second-level offsets, and any
  unrecognized footer token fail closed at parse time rather than retaining
  the last recorded offset. What remains: a wider zone subset and the unsupported
  footer rule forms above.

  A TZif blob without a footer (TZif v1) has no recurring future rule: past the
  last explicit transition the last recorded offset is retained as a fixed
  offset extension, which must not be read as a future DST guarantee. The
  embedded zones are v2/v3 with footers, so this path is not exercised by the
  built-in dataset. Naive civil dates are accepted only for years 1900..2200;
  raw epoch timestamps are not bound by that range. Reference epochs are
  regenerated against system `zoneinfo` by `scripts/gen_tz_calibration.py`.

- Quantized / half-precision boundary dtypes (float16 / int8 / uint8) are wired
  through the static schema-contract, binder input encoding and output decoding
  slice, with schema-declared `scale` / `zeroPoint` and host round-trip /
  rejection tests. On-device kernel coverage and numeric-tolerance stability for
  half/int8 graphs are not yet verified (design §16.1); no on-device INT8/FP16
  commitment is made in this release. The default and fully verified path remains
  dense FP32.

The full design contract lives in `dev/tabular-design.md`.
