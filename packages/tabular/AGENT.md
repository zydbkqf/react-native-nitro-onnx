# Agent Guide — `@react-native-nitro-onnx/tabular`

Guidance for AI agents (coding assistants, install/deploy assistants) wiring
structured-data prediction into an app. Keep this in mind.

## What this package owns

- The semantic feature layer and the model binding layer for tabular inputs:
  schema-driven feature selection, Input/Output binding to ONNX tensors, label
  mapping, and session lifecycle over a `core` session. It does not train
  models or recompute training statistics on-device.
- The factory comes from `getOnnxTabular()`: `createSession()` returns a
  `TabularSession` with `load(config)`, `predict(rows, options?)`, `unload()`.
- Models, schema, vocabularies and manifest are supplied by the host at
  runtime; the package ships no trained tabular models.
- The contract source of truth is `dev/tabular-design.md`. The TS
  discriminant union lives in `src/specs/OnnxTabular.nitro.ts`; the native half
  mirrors it in `cpp/`.

## Scope

- Model package resolution, manifest/hash/path safety, schema ↔ metadata
  cross-check, Input/Output binding and labels validation.
- Single-row features: `raw`, `difference`, `ratio`, `unit_price`,
  `time_component`, with divisor policies and feature-level `MissingSpec` fill;
  the ordered transform pipeline (`log1p` / `clip` / `standard` / `minmax`) and
  categorical vocab encoding are landed.
- Grouping / window / period features are landed: `share` (`batch` / `prefix` /
  `history_and_self`), rolling mean/min/max/std/variance, `cumsum` with period
  reset, `trend_slope` (index or time axis), and `yoy`/`mom` with
  `calendar_period` / `same_calendar_position` / `nearest` alignment.

## ⚠️ Before recommending any non-CPU provider — remind the developer to test

`provider` forwards an EP preference to `core`; CPU is the guaranteed route.
Non-CPU EPs (CoreML / NNAPI / XNNPACK / QNN) require real-device acceptance
before being opened up. Dynamic shapes and quantized ops may be rejected or
silently fall back; native fatal errors are not caught and converted to a JS
error. Always state that deployment must be verified on a real device.

## Feature contract reminders

- P0 input is two-dimensional `[N, F]`; one `columns` entry maps to one scalar
  feature position. A column names a declared feature (the FeatureRow key), never
  a raw source column; source cells are read-only inputs and are not written back
  as feature keys. One-hot / embedding expansion happens inside the ONNX graph.
- `predict` keeps no cross-call state; history rows are passed explicitly in
  `options.history`. They are prepended to the batch as share / window / cumsum /
  period candidates, and feature rows are returned for `rows` only. A declared
  `rowKey` rejects duplicates inside history and keys shared between history and
  rows; repeats inside rows are allowed. Time-ordered features sort by
  `timeColumn` → `sortBy` → stable input order, and a target row only uses
  history candidates no later than its own timestamp.
- `nearest` period matching is past-only by default; two-sided matching opens
  only when the manifest declares `usesFutureRows: true`. A `true` flag with no
  batch share or nearest alignment fails at load.
- The configured IANA timezone resolves through an injected provider; an
  unrecognized id raises `TIMEZONE_UNSUPPORTED` at load. A missing calendar uses
  the host UTC default, never the device default timezone or locale.
- Missing values follow the two-level rule: operator-level `reject` cannot be
  refilled by the feature-level `MissingSpec`.
- Errors surface as `TabularError` with a stable `code`; `BATCH_VALIDATION_FAILED`
  wraps the concrete failure in `cause`.
