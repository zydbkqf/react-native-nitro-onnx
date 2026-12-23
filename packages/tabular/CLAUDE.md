# Claude Code Guide — `@react-native-nitro-onnx/tabular`

Project-specific guidance for Claude Code wiring structured-data prediction into
an app. When you suggest a feature, binding or provider, follow this.

## What this package owns

- Semantic feature layer + model binding layer for tabular inputs over a `core`
  session: schema-driven feature selection, Input/Output tensor binding, label
  mapping, session lifecycle. No on-device training, no recomputed training
  statistics.
- Factory: `getOnnxTabular()` → `createSession()` → `TabularSession`
  (`load` / `predict` / `unload`).
- Models, schema, vocab, manifest come from the host at runtime; the package
  ships no trained models.
- Contract source of truth: `dev/tabular-design.md`. TS spec:
  `src/specs/OnnxTabular.nitro.ts`; native mirror in `cpp/`.

## Editing rules

- Keep the TS discriminant union, schema JSON and C++ SchemaParser in agreement;
  a new feature operator means adding it to all three in the same change.
- Add a wire error code to both `src/internal/errors.ts` and the C++
  `cpp/TabularErrors.def`; the consistency test fails when the two sets differ.
- Continuous features share the `ContinuousBase` attributes (`transform`,
  `missing`); do not reintroduce per-branch copies. Grouping goes through
  `grouping: GroupingSpec`, never a flat `groupBy` on the branch.
- Execution order: source parse → operator → MissingSpec fill → transform →
  one more MissingSpec pass for transform-produced missing → InputBinding.
- FeatureRow keys are feature names only; a source column is a read-only input
  and must not be written back as a feature key. Binding `columns` name declared
  features, not raw sources; load-time rejects duplicate names, unconsumed
  features, dangling columns and empty identifiers.
- Reuse `core` for Environment / Session / Tensor / Metadata / EP; do not open
  a second ORT instance or expose an ORT handle.

## Local checks

After changing code run: `npm run typecheck`, `npm run test:errors`,
`npm run test:parser`. The `test:parser` host binary compiles the pure-logic C++
TUs (parser / manifest / contract / cell parsing / feature engine / path
containment / materialized dir / state machine) and does not link ONNX Runtime;
binder Tensor and numeric paths are only covered by the Android / iOS
end-to-end harness. `cpp/tests/` is excluded from the npm package and from the
podspec sources.

## Scope vs later

- Landed: package resolution, manifest/hash/path safety, metadata cross-check,
  binder + labels validation, single-row features (`raw`, `difference`,
  `ratio`, `unit_price`, `time_component`) with divisor policies and
  `MissingSpec` fill, the ordered transform pipeline, categorical vocab
  encoding, `share` (`batch` / `prefix` / `history_and_self`), rolling
  windows (`rows` and `duration`), `cumsum` with period reset, `trend_slope`
  (index or time axis), `yoy`/`mom` with all three alignments, explicit
  `history` rows with rowKey validation, time-ordered sorting and
  prior-timestamp filtering, nearest two-sided gating via `usesFutureRows`, and
  the injected IANA timezone provider (no device tz/locale; an out-of-subset id
  raises `TIMEZONE_UNSUPPORTED`).
- Real-rule DST ambiguity / nonexistent-time detection is landed: the
  reverse-lookup provider interface, unified `parseDateInput`, and frozen
  `dateFormat` template dialect sit on an embedded fixed-version IANA tzdb subset
  (snapshot `2026f`) shared by both ends, with host `zoneinfo` calibration and
  two-end simulator/device consistency. A zone outside the subset raises
  `TIMEZONE_UNSUPPORTED` at load instead of falling back to UTC. The TZif
  reader is a restricted footer subset (Mm.w.d rules; no Jn/day-of-year), and
  an unrecognized footer fails closed at parse. A footer-less v1 blob keeps the
  last offset as a fixed extension past its explicit transitions (no future DST
  guarantee); naive civil dates are accepted for 1900..2200, raw epochs
  outside that range are allowed. Calibration epochs: `scripts/gen_tz_calibration.py`.
  See design §5.6.

## Non-CPU provider

`provider` is an EP preference; CPU is guaranteed. Non-CPU EPs need real-device
acceptance before being advertised; state the device-test requirement explicitly.
