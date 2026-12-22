# @react-native-nitro-onnx/tabular

On-device structured-data prediction: schema-driven feature binding and
classification / regression over ONNX TreeEnsemble / MLP models, built on
`@react-native-nitro-onnx/core`.

> Status: M1 skeleton. The TS contract (`src/specs/`) and error taxonomy are
> landed; the C++ session, binder and platform integration follow the contract
> in `dev/tabular-design.md` v0.6.

## Install

```sh
yarn add @react-native-nitro-onnx/tabular
```

The package pulls `@react-native-nitro-onnx/core` and the platform ONNX Runtime
runtimes. Autolinking does not follow transitive dependencies, so the runtime
modules are present through this package's dependencies.

## Usage

```ts
import { getOnnxTabular } from "@react-native-nitro-onnx/tabular";

const tabular = getOnnxTabular();
const session = tabular.createSession();

await session.load({
  modelPackage: { path: "models/credit-default", base: "absolute" },
});

const predictions = await session.predict([
  { age: 42, income: 8.4, debt: 1.1, credit: 0.6 },
]);

console.log(predictions[0]); // { task: "classification", label: "…", classIndex: 1, probabilities: [0.2, 0.8] }

await session.unload();
```

## Contract

- **Schema** (`TabularSchema`): task, time column, calendar policy, features,
  input bindings, output binding. See `src/specs/OnnxTabular.nitro.ts`.
- **Model package**: `model.onnx`, `schema.json`, `manifest.json` (revision,
  hashes, `usesFutureRows`), optional `vocab/`.
- **Errors**: coded `TabularError`; batch validation returns a
  `BATCH_VALIDATION_FAILED` envelope with a `cause` reused from the top-level
  code set.

## Scope

- M1: package resolution, manifest/hash/path safety, metadata cross-check,
  input/output binding and labels validation, single-row features + small MLP.
- M2: rows/duration windows, grouping, history, cumsum, yoy/mom, trend_slope.

The full design contract lives in `dev/tabular-design.md`.
