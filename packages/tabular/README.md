# @react-native-nitro-onnx/tabular

On-device structured-data prediction: schema-driven feature binding and
classification / regression over ONNX TreeEnsemble / MLP models, built on
`@react-native-nitro-onnx/core`.

> Status: M1 skeleton. The package loader, manifest/hash/path safety, metadata
> cross-check, input/output binding and labels validation are landed; the C++
> session and binder follow the contract in `dev/tabular-design.md` v0.6.
> The feature-calculation layer (derived features, categorical encoding,
> history/window features) is **not implemented in M1** — see [M1 boundary](#m1-boundary).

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

// Each row's values must already be the numeric scalars the model expects.
// Strings and booleans are rejected at this layer; categorical encoding and
// derived features are produced by the M2 feature layer.
const predictions = await session.predict([
  { age: 42, income: 8.4, debt: 1.1, credit: 0.6 },
]);

console.log(predictions[0]); // { task: "classification", label: "…", classIndex: 1, probabilities: [0.2, 0.8] }

await session.unload();
```

## Contract

- **Schema** (`TabularSchema`): task, features, input bindings, output binding.
  The TS spec (`src/specs/OnnxTabular.nitro.ts`) carries the full M1+M2 contract;
  the native M1 reader accepts only the raw direct-read subset listed below.
- **Model package**: `model.onnx`, `schema.json`, `manifest.json` (revision,
  hashes, `usesFutureRows`), optional `vocab/`.
- **Errors**: coded `TabularError`; batch validation returns a
  `BATCH_VALIDATION_FAILED` envelope with a `cause` reused from the top-level
  code set.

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

## M1 boundary

**Implemented in M1**

- Package resolution, manifest parse, raw-byte SHA-256 verification and path
  containment checks.
- Model metadata cross-check (names, dtype, rank, fixed feature/output widths,
  batch axis). The batch axis accepts only `-1` (dynamic); a static batch of any
  extent is rejected at load because M1 has no per-row/static-batch scheduler.
  The output batch axis matches the resolved input batch contract.
- Input binding to dense FP32 tensors; output activation (softmax / sigmoid /
  identity) and probability range / sum validation; label mapping.

**Not implemented in M1 (load-time rejection)**

- Derived continuous operators: ratio, difference, share, unit_price,
  time_component, yoy, mom, rolling_mean/min/max/std/variance, trend_slope,
  cumsum, and any `transform` / `missing` / `grouping` / `window` /
  `alignment` / `match` / `reset` / `missingBehavior` configuration.
- A `raw` feature binds to exactly one source column; M1 has no alias layer, so
  the feature `name` must equal its `source` column. A multi-source raw feature
  or a renamed alias fails at load with `CONFIG_INVALID`.
- Categorical vocab lookup, `unknownId` / `missingId` fallback encoding, and
  history / window feature assembly. In M1 a `categorical` block may be absent or
  an empty array; a non-empty one fails at load with
  `FEATURE_DEPENDENCY_UNSUPPORTED`. Other unsupported operators or extra fields
  fail with `TRANSFORM_INVALID` / `CONFIG_INVALID` instead of being silently
  ignored.
- History rows are accepted on the predict call but are not consumed by M1.

**M2**

- Rows/duration windows, grouping, history, cumsum, yoy/mom, trend_slope and
  the categorical/feature encoding layer.

The full design contract lives in `dev/tabular-design.md`.
