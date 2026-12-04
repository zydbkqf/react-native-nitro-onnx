# API & Compatibility Policy

This document defines what may change in a `patch`, `minor` and `major` release of
`@react-native-nitro-onnx/vision`, what counts as stable public API, and how the
JavaScript surface, the generated Nitro ABI and the companion packages line up.

## Semver classification

### Patch (third digit) — must stay source- and ABI-compatible

Allowed:

- Bug fixes that keep signatures, result shapes and default values.
- Internal refactors inside `cpp/`, `include/` and generated glue.
- New internal helpers, headers and CMake targets not reachable from JS.
- Documentation and example updates.
- Provider fallback behavior that does not change the public result contract.

Not allowed:

- Renaming or removing any exported symbol, type, method or property.
- Changing a parameter's optionality, type, default value or result type.
- Adding a required field to a public struct.
- Changing error `code` values or the wire prefix.

### Minor (second digit) — additive, backward compatible

Allowed:

- New optional parameters with documented defaults.
- New exported task objects, factories, methods and result fields.
- New optional config fields and new enum members the caller does not have to
  handle exhaustively.
- New supported pixel formats, decoders or providers behind explicit opt-in.
- New companion packages consumed automatically as dependencies.

Not allowed:

- Removing or renaming a stable member.
- Making an optional parameter required.
- Tightening or loosening a validation that changes which inputs reject.
- Changing inference output for a previously supported model without a migration
  note.

### Major (first digit) — breaking changes

Required for:

- Removing or renaming stable members, types or enum members.
- Changing signatures, optionality, defaults or result shapes.
- Changing the error taxonomy or wire format.
- Dropping a platform, ABI, provider or model family advertised as supported.
- Any change that forces consumers to edit working code.

## Stable public API

The following are stable and covered by the policy above:

- `getOnnxVision()` and the `OnnxVision` factory surface.
- `Detector`, `Segmenter`, `Ocr`, `ImageEmbedder`, `FaceRecognizer` methods and
  readonly properties.
- `Quad`, `Image` and all plain result/config types re-exported from
  `src/index.ts`.
- The `ErrorCode` union and `VisionError` class, including the six codes. The
  wire-prefix parser that builds a `VisionError` from a native `Error` is
  internal; only the resulting `VisionError` and `ErrorCode` are public.
- The documented state machine (`idle / loading / ready / failed`) and the
  load / reload / unload lifecycle.
- The sync/async boundary: load and inference are `Promise`; state and geometry
  accessors are sync.

## Internal implementation — free to change

The following are **not** public API and may be renamed, moved or removed without
a major release, as long as the stable surface keeps working:

- `ImagePipeline`, `ImageCodec`, `ImageTensor`, `ImageGeometry`, `TensorSpec`,
  `PipelineConfig`, `PipelineOutputSpec`, `DecodeOptions`, `ImageContainer`,
  `OrientationPolicy`, `TensorDType`. These are declared in the spec for codegen
  but are not re-exported from `index.ts`.
- All `cpp/`, `include/` and `nitrogen/generated/` internals.
- CMake target names, static helper functions, file layout inside the package.
- The `x0..y3` flat `Quad` accessors: retained for compatibility now; removal is a
  future major. Prefer `p0..p3` in new code.
- Provider selection internals, thread-pool sizing and preprocessing plan layout.
- The `nv::<code>:` wire parser and any helper that normalizes a native `Error`
  into a `VisionError`; not re-exported from the package entry point.

## Type transfer rules

- **Plain structs** (`Detection`, `Segmentation`, `TextLine`, `Embedding`,
  `TextRegion`, `Box`, `Point`, `Keypoint`) cross module boundaries by value and
  may be passed to other package code.
- **Hybrid objects** (`Image`, `Quad`) are Nitro host objects. They must not be
  handed to the core tensor channel or another package's native boundary; keep
  them inside the vision surface.
- A value produced by one factory must be handed back to that same module's
  methods; an `Image` decoded here rejects when passed as another module's
  foreign hybrid object.

## Native ABI ↔ JavaScript API coupling

The Nitro codegen derives the native C++ spec headers from the TypeScript spec:

- A change to a public method's name, parameters, return type or `optional`
  status regenerates the shared C++ spec and breaks the compiled native ABI.
- Such a change is never a patch, even if the JS source still compiles.
- Additions to a hybrid object are additive only when they are optional and do not
  alter existing virtual method slots.
- The JS `lib/index.d.ts` is regenerated from `src/`; it is not hand-edited.

## Companion package version alignment

`vision` consumes:

- `@react-native-nitro-onnx/core`
- `@react-native-nitro-onnx/runtime-android`
- `@react-native-nitro-onnx/runtime-ios`

These are shipped as regular dependencies and are pinned to the **exact same
release** as `vision`. The C++ headers and session contract in `core` are compiled
against the vision build; a mismatched `core` or runtime is not a supported
combination. `runtime-android-qnn` is an optional opt-in for Qualcomm HTP and is
not installed by default; see the architecture document for its relationship to
`runtime-android`.

`peerDependencies` (`react`, `react-native`, `react-native-nitro-modules`) are
compatibility ranges; the listed minimums are the tested floors.

## What is not covered

- Accuracy or numerical parity across providers: a provider that accepts a graph
  may partition and run it differently. Numerical drift between EPs is an
  implementation detail unless a documented contract says otherwise.
- Performance numbers: timelines and speedups in evidence notes are observations,
  not stability commitments.
