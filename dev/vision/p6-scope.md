# Phase 6 — Public API Freeze & Release Readiness

Goal: freeze the public TypeScript / Nitro surface of
`@react-native-nitro-onnx/vision`, remove dead and experimental exports, document
the compatibility contract, and produce the packaging checks and release
validation checklist a third-party install needs.

Scope is the **vision package only**. `core`, `runtime-*` and `speech` are not
audited or changed in this phase.

> This file is the scope and acceptance contract. The frozen reference lives in
> [`API.md`](../../packages/vision/docs/API.md); compatibility rules in
> [`API_COMPATIBILITY.md`](../../packages/vision/docs/API_COMPATIBILITY.md); internal layout in
> [`ARCHITECTURE.md`](../../packages/vision/docs/ARCHITECTURE.md).

## Locked decisions

| Question | Decision |
| --- | --- |
| Audit scope | Vision package only; core/speech untouched |
| Legacy `OnnxIntegration` / `OnnxSession` specs | Delete from source, `lib/specs` and generated artifacts. Internal C++ `integration/` layer stays (Detector still references `native_detect`) |
| `unload()` lifecycle | All five task objects expose `unload(): void`; Detector and OCR gain the missing native release path, aligned to the Segmenter generation guard |
| Error contract | Structured errors: TS declares an `ErrorCode` union and a `VisionError`; the native code carries a code across the boundary and the JS surface reconstructs a typed rejection |
| OCR entry points | Keep `recognizeImage(image, boxes)` only; no `recognizeFromFile/Bytes` in this freeze. The constraint (boxes come from the Detector, one shared decode) is documented |
| Quad accessors | Keep both `p0..p3` and `x0..y3` frozen; the flat accessors are documented as compatibility aliases, removable in a future major |
| Examples | Markdown tutorials following the `speech/docs/examples/` pattern; no standalone example app |
| QNN runtime | Not an automatic dependency; manual install steps and current support tier are documented |
| Release validation | Produce a checklist document only; no GitHub Actions matrix in this phase |

## P6-A — Public API Audit

### Public surface inventory

Single entry point: `getOnnxVision(): OnnxVision`. The module factory exposes
five task objects, two quad factories, decode and document rectification:

- `createDetector()`, `createSegmenter()`, `createOcr()`,
  `createImageEmbedder()`, `createFaceRecognizer()`
- `createQuad(points)`, `createQuadFromBox(box, origin?)`
- `decodeFromFile(path)`, `decodeFromBytes(bytes)`,
  `rectifyDocument(image, quad, options?)`
- `version`

### Audit findings and disposition

| # | Finding | Disposition |
| --- | --- | --- |
| A1 | `lib/specs/OnnxSession.nitro.*` and `OnnxIntegration.nitro.*` are dead JS surface: not registered natively, not referenced by `src`, marked `@deprecated` | Delete the four files; no C++ hybrid spec exists for them, so no native removal |
| A2 | `lib/index.d.ts` is stale: embedder / face recognizer family (`Embedding`, `ImageEmbedder`, `FaceRecognizer`, `FaceRegion`, `EmbedderConfig`, `FaceRecognizerConfig`, `EmbeddingPooling`, `EmbeddingOutputConfig`) is missing from the export list although `src/index.ts` exports it | Regenerate `lib` from `src`; add a clean-`lib` step so stale output cannot ship |
| A3 | `Segmenter`, `ImageEmbedder`, `FaceRecognizer` expose `unload()`; `Detector` and `Ocr` do not, though both already carry a generation-guarded `State` | Add `unload()` to Detector and OCR; release both recognizer and classifier slots in OCR; document the in-flight call rule |
| A4 | Native errors carry an `Error::Code` enum (`InvalidArgument`, `UnsupportedFormat`, `UnsupportedOperation`, `DecodeFailed`, `OutOfMemory`, `Internal`) mapped through core `NativeError`, but the TS surface declares no error type; the Nitro bridge converts any C++ exception to a plain `JSError(what())` with message only | Freeze a structured error contract (see B3) |
| A5 | Internal spec types (`ImagePipeline`, `ImageCodec`, `ImageTensor`, `ImageGeometry`, `TensorSpec`, `PipelineConfig`, `PipelineOutputSpec`, `DecodeOptions`, `ImageContainer`, `OrientationPolicy`, `TensorDType`) are declared in the spec but not re-exported | Stay internal; documented as such in `API.md`. They may be referenced by internal headers and examples, but are not public API |
| A6 | `provider` shorthand is repeated across six configs (`DetectorConfig`, `OcrConfig`, `OcrClassifierConfig`, `SegmenterConfig`, `EmbedderConfig`, `FaceRecognizerConfig`), with a documented precedence over `session.executionProviders` | Keep the shorthand as a documented sugar for `executionProviders`; precedence is frozen and recorded in `API_COMPATIBILITY.md` |
| A7 | `package.json` has a stray legacy `"react-native": "lib/index.js"` field | Remove |
| A8 | No `exports` map; only `main` / `types` | Add an `exports` map resolving `.` to `lib/index.js` and `lib/index.d.ts`; no subpath exports in this freeze |
| A9 | OCR has no file/bytes inference entry, unlike the other four objects | Intentional; keep `recognizeImage` only and document why |
| A10 | Single-package install closure: vision depends on `core`, `runtime-android`, `runtime-ios` pinned to the exact same version; `runtime-android-qnn` is opt-in | Verify the closure on a clean install; QNN stays manual (see P6-D) |

### Consistency rules confirmed as frozen

- **Loading:** every task object uses `loadFromFile(path, config?)` and
  `loadFromBytes(bytes, config?)`, off the JS thread; `state` is a sync readonly
  property.
- **Async boundary:** load and inference entries return `Promise`; state, labels,
  dimensions and geometry accessors are sync. No sync inference is exposed.
- **Config layering:** config values captured at load are defaults; per-call
  options override them once. Validation of arguments happens before the worker
  is occupied.
- **Data transfer:** plain structs (`Detection`, `Segmentation`, `TextLine`,
  `Embedding`, `Box`, `Point`, `TextRegion`) cross module boundaries by value;
  `Image` and `Quad` are HybridObjects and must not be handed to the core tensor
  channel.
- **Lifetime:** a loaded session, plan and label/charset table are owned by the
  task object. In-flight calls hold a `shared_ptr` snapshot, so an `unload()` or
  reload during inference finishes on the old model. A failed reload keeps the
  previously serving model.

## P6-B — API Freeze

### B1 — Remove dead surface

- Delete `lib/specs/OnnxSession.nitro.{d.ts,js}` and
  `lib/specs/OnnxIntegration.nitro.{d.ts,js}`.
- Confirm no `src` file, generated registration or pod/gradle manifest references
  them; the internal C++ `cpp/integration/` sources remain.

### B2 — Lifecycle parity

- Add `unload(): void` to `Detector` and `Ocr` in the spec and native objects:
  lock the state mutex, bump the generation, reset the loaded slot(s), return to
  `IDLE`. OCR resets recognizer and classifier slots and both generations.
- Mirror the Segmenter rule: a late load/unload commits only when its generation
  is current; an in-flight inference completes on its snapshot.

### B3 — Structured errors

- Freeze the code union from the native taxonomy:
  `invalid_argument`, `unsupported_format`, `unsupported_operation`,
  `decode_failed`, `out_of_memory`, `internal`.
- Native side: validation boundaries throw a code-carrying error; bare argument
  checks map to `invalid_argument`, unexpected exceptions to `internal`.
- Bridge constraint: the Nitro Promise rejection reaches JS as a plain
  `JSError(message)`; non-message fields cannot be attached by the C++ bridge
  directly. The code travels in a stable wire prefix, and the JS entry surface
  catches the rejection, parses it, and rethrows a `VisionError` carrying
  `code` and `message`. Document that caught errors from raw hybrid objects
  bypassing the JS wrapper remain plain `Error`s.
- `API.md` lists every code, its meaning and when it is rejected.

### B4 — Export hygiene

- `src/index.ts` is the single source of the public export list; `lib/index.d.ts`
  is regenerated, not hand-edited.
- Add an `exports` map; keep `main` / `types` for older toolchains.
- Record which types are stable public and which are internal in
  `API_COMPATIBILITY.md`.

## P6-C — Documentation & Examples

### Documents

- `API.md` — every public symbol, signature, parameter default, result shape,
  state machine, sync/async boundary, error code and lifecycle rule.
- `API_COMPATIBILITY.md` — semver classification (patch / minor / major), the
  stable public list, the internal-implementation freedom boundary, the native ABI
  ↔ JS API coupling, and the cross-package exact-version alignment rule.
- `ARCHITECTURE.md` — internal package split (core / runtime-android /
  runtime-ios / vision), C++ target layout, pixel-to-tensor-to-result data flow,
  and which pieces a consumer never needs to name.

### Examples (`docs/examples/`)

Task-focused markdown, each with load → input → result:

1. YOLO object detection — model load, image input, boxes.
2. Image segmentation — mask, box-local extent, overlay scaling.
3. PaddleOCR — detection boxes, 0/180 classifier, recognition flow.
4. Document processing — document detection, quad, rectify/warp.
5. Face recognition — five-point alignment, embedding, cosine similarity in JS.
6. Generic image embedding — custom model, pooling, vector output.
7. MoveNet — keypoint detection and result handling.

### Guides

- Install and platform configuration (Android / iOS).
- Model download and licence responsibility; no weights ship in the package.
- Model input/output configuration guide.
- `PixelFormat` and `NativeImage` usage, including copy rules for JS-origin bytes.
- Common errors and troubleshooting.
- Minimum OS versions, ABIs and EP support tiers.

Examples reference lawfully distributable models or require the caller to supply
weights; research-only weights are never bundled.

## P6-D — Packaging & Distribution

- Verify `exports`, `types`, `files`; confirm test, bench and oracle sources are
  excluded from the tarball.
- Check Android Gradle, CMake and iOS Podspec/SPM wiring and dependency closure.
- Confirm `peerDependencies` (react, react-native, react-native-nitro-modules)
  versus shipped dependencies (`core`, `runtime-android`, `runtime-ios`).
- Inspect the built npm tarball for required headers, sources and manifests;
  review the 16 MB vendored codec sources for what each platform actually needs.
- Clean-install check: a fresh RN template installs vision and reaches a first
  inference, without naming internal packages.
- Release build and per-ABI / per-platform product review.

## P6-E — Release Validation

Produce `dev/vision/RELEASE_CHECKLIST.md` only; no CI automation in this phase. The
matrix covers:

- Android real device and emulator; iOS real device and simulator.
- Debug and Release builds.
- Fresh install and upgrade install.
- CPU inference; optional EP where the platform build supports it.
- End-to-end run of every public example.
- Baseline performance and memory regression after unload/reload cycles.

The checklist is the gate before tagging; packaging, type declaration and
platform-config issues must be caught there, not at release time.

## Out of scope

- Auditing or changing `core`, `runtime-*` or `speech` public surfaces.
- New task objects, new model decoders or camera capture integration.
- Automated CI device matrix, benchmark harness or published performance numbers.
- Exposing the raw `Session` / generic tensor run API to JavaScript.
