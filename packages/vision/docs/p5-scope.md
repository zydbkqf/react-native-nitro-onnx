# Phase 5 — Vision Runtime & API Stabilization

Goal: stabilize model loading, image input, inference execution, resource
lifetime and cross-platform behaviour, so Phase 6 can freeze a public API on
evidence rather than on the set of ONNX Runtime features that happen to compile.

Phase 5 keeps the five public objects (`Detector`, `Segmenter`, `Ocr`,
`ImageEmbedder`, `FaceRecognizer`). It extracts shared runtime rules; it does
not merge them into one `ModelObject`.

> Implementation status and measurements live in [`p5-evidence.md`](./p5-evidence.md). This file stays the scope and acceptance contract.

## Exit criteria

- One load/replace/unload rule and one session-run rule across all five objects.
- Sync/async boundaries are documented and tested, including unload during an
  in-flight call.
- Batch exists only where measured useful; explicit batch calls reject models
  that cannot batch.
- A native camera frame can enter Vision without a JavaScript ArrayBuffer copy.
- Both platforms pass the regression matrix, including memory and stress runs.
- Every non-deferred EP has a documented support tier and a reproducible
  measurement, not just "it loads". XNNPACK and QNN are the explicit exception
  until upstream ONNX Runtime access is restored; they are not exit criteria.

## P5-A — Inference Runtime

Unify how a loaded model is acquired, invoked, replaced and released.

### Rules

- **Session invocation.** Add an internal `SessionInvoker` over
  `NativeSession`. It validates input names/count once at load, runs, checks
  output count, and defines output lifetime.
- **Output lifetime.** Tensors returned by `NativeSession::run` are owned by the
  session and valid only until the next call on that invoker. They are decoded
  or copied before returning to the caller. No `core::Tensor` crosses an
  `await`.
- **Concurrency.** Initial contract is one in-flight `Run` per session. CPU EP
  tolerates concurrent `Run`, but NNAPI/QNN/CoreML do not all guarantee it.
  Concurrency becomes opt-in per EP only after P5-E measures it; parallel
  throughput otherwise comes from multiple sessions or batch.
- **Model slot.** Extract an internal `ModelSlot<Engine>` handling state,
  generation, install-on-success and unload. A failed load leaves the old engine
  active. In-flight calls hold `shared_ptr<Engine>`, so unload during inference
  finishes on the old engine and never dangles.
- **Sync/async boundary.** Native inference stays synchronous and borrowed. The
  Nitro objects own the Promise and the worker-thread hop. No async callback is
  introduced into the native layer.
- **Memory stability.** Stress repeated load, unload, reload, sequential runs
  and concurrent calls while tracking RSS/PSS; record the baseline before P5-B
  and P5-E add paths.

### Acceptance

- Repeated load/replace/unload races have deterministic generation outcomes.
- Concurrent callers all complete but do not overlap inside a serialized session.
- An unload during inference completes on the old engine with no use-after-free.
- The same object can be reloaded after a failed load without losing the old
  model.

## P5-B — Batch Inference

Batch only where there is a measured reason. This is not an API-completeness
exercise.

### Scope

- **Embedding and face recognition first.** Face crops share a fixed input size,
  so `[N,3,H,W]` is straightforward and the payoff is direct.
- **OCR recognition second.** Recognition crops are variable-width; batch by
  width buckets and pad to bucket width, then map results back by index.
- **Detector/Segmenter only if the model genuinely declares batch.** A loop over
  images is not a batch implementation.

### Contract

- Add `maxBatchSize` (default 8; `0` or negative rejected). Inputs larger than
  the limit are split into chunks, and results preserve input order.
- At load, inspect the model batch dimension. A fixed dimension of 1 means the
  model cannot batch.
- **Explicit batch entry points reject a non-batch model** with a clear error.
  Existing multi-region calls may still use a per-item loop for compatibility,
  but that loop is an implementation detail and must not be presented as batch
  inference.
- Empty input returns an empty result without running the model.
- One model run is atomic: if a chunk fails, the call rejects. Do not return a
  partially filled array.
- Output must be rank 2 with first dimension equal to the chunk size; a mismatch
  is an error, not a reason to silently retry one item at a time.
- JS shape stays stable: `FaceRecognizer.recognize*` still returns
  `Embedding[]`; OCR results still map one-to-one to input regions.

### Acceptance

- 3-face and 8-face batches beat per-face loops in median latency; peak memory
  stays bounded.
- Non-batch models reject the explicit batch API and still work through the
  existing single-item path.
- OCR bucket padding does not change recognition output relative to single-item
  recognition beyond normal numerical tolerance.

## P5-C — NativeImage Contract

This is the contract that decides whether a future camera can feed Vision
directly, without `JS ArrayBuffer → native copy → inference`.

### Existing base

`ImageBuffer` already supports multi-plane storage, row/pixel stride and
`adopt` with a `shared_ptr<void>` owner. `NativeImage` already distinguishes
native from host hosting, and `NativePipeline::process` can write into a
caller-owned `TensorBuffer`. P5-C closes the contract rather than replacing it.

### Contract

- **Pixel semantics.** One definition for `PixelFormat`, plane count,
  `rowStride`, `pixelStride`, logical width/height and plane dimensions. A view
  with inconsistent strides is rejected at entry.
- **Format behaviour.** RGB/BGR and RGBA/BGRA reorder channels; Gray stays one
  channel; NV12/NV21/I420 stay multi-plane and require an explicit `YuvMatrix`.
  Alpha is dropped or premultiplied according to the configured `AlphaMode`.
- **Precedence.** Semantic order is: orientation normalisation → crop in
  oriented coordinates → colour/alpha conversion → resize/interpolation →
  layout + normalise. Crop and resize stay folded into one geometry mapping; no
  intermediate image is materialised.
- **Orientation.** Define all eight EXIF-style orientations. P5-C accepts them
  and normalises to `Up` before crop; unsupported metadata is rejected. A frame
  declared `Up` is never guessed to be rotated.
- **Ownership.** `NativeImage` owns or retains its pixels through
  `shared_ptr<void>`; platform owners (`CVPixelBuffer`, `AHardwareBuffer`) retain,
  lock and unlock in their deleter. A borrowed view is valid only for a
  synchronous call. An asynchronous consumer must hold a retaining handle.
- **No forced copy.** A native caller can adopt an external buffer and preprocess
  in place. The JS path may copy when host-affinity requires it; that copy is a
  property of the host buffer, not of the unified interface.
- **Native entry.** Define a frame descriptor carrying `NativeImage`,
  `YuvMatrix`, orientation, timestamp and sequence. Camera integration uses this
  entry; `HybridImageSpec` remains the JavaScript path only.

### Acceptance

- A three-plane padded YUV frame preprocesses correctly and reaches inference.
- Owner refcount drops only after an async consumer finishes.
- Reusing or unlocking a frame during an async call is impossible through the
  API, not merely documented as forbidden.
- Rotation and crop precedence is covered by a fixture for each orientation.

## P5-D — Runtime Regression

Continuous during A–E; final gate before P6.

- **Cross-platform consistency.** Same models, same inputs, same expected
  ordering on iOS and Android; compare outputs with tolerance, not exact floats.
- **Input matrix.** RGB/BGR/RGBA/BGRA/Gray/NV12/NV21/I420, padded strides,
  non-multiple-of-16 sizes, all orientations.
- **Lifecycle stress.** Repeated load/unload/reload, failed load followed by
  successful load, unload during inference, concurrent load races.
- **Inference stress.** Sequential runs, concurrent calls, batch chunks,
  long-running sessions; track peak memory and RSS/PSS drift.
- **Model separation.** Regression CI uses small committed fixtures; real models
  are optional environment-driven checks. Do not make CI depend on
  non-public or restrictively licensed weights.

Acceptance: both platforms green on the matrix; memory returns to baseline after
unload; no growth across repeated cycles beyond a recorded threshold.

## P5-E — Execution Provider Evaluation

P5-E decides which EPs ship, which stay experimental, and which are not
recommended. It does not promise all five as public capabilities.

### EP scope

| EP | Android | iOS | Purpose |
| --- | --- | --- | --- |
| CPU | Baseline | Baseline | Reliable fallback everywhere |
| XNNPACK | Primary | Primary | General CPU acceleration |
| QNN HTP | Primary | — | Qualcomm NPU |
| NNAPI | Evaluate | — | Generic Android acceleration |
| CoreML | — | Primary | Apple GPU / Neural Engine |

Start from CPU/XNNPACK, then evaluate NNAPI/CoreML per device and model.

> **Deferred (2026-12-04).** XNNPACK and QNN evaluation is deferred because
> upstream `microsoft/onnxruntime` source and custom Android build access are
> currently unavailable. The repository runtime is pinned to ONNX Runtime
> 1.28.2 (sherpa-onnx v2.0.3); the benchmark AARs used for the device attempt
> were Maven 1.28.0/1.29.0. Both AARs reject HTP V79 before device creation;
> XNNPACK is absent from the Maven AAR, while `runtime-android-qnn` declares it
> but was not measured. CPU and CoreML evidence stands. XNNPACK/QNN remain
> follow-up work, not a Phase 5 exit blocker.


### Android build policy

Treat QNN and NNAPI as mutually exclusive release configurations, not as two EPs
to combine in one artifact:

- `cpu-xnnpack` — universal baseline.
- `cpu-xnnpack-qnn` — Qualcomm NPU build.
- `cpu-xnnpack-nnapi` — generic hardware-acceleration build.

QNN and NNAPI must not appear in the same Android distribution. This is a
build/release constraint for this project, not a preference: they are separate
ORT build products with conflicting vendor accelerator dependencies, so do not
treat them as freely combinable EP switches. Keeping them apart also avoids two
overlapping hardware paths with unpredictable EP priority and fallback.

NNAPI is worth evaluating but is not the default Android accelerator. Its
performance depends on driver and operator partitioning; NNAPI CPU fallback can
be slower than ORT CPU kernels. Validate vendor coverage, actual GPU/NPU/CPU
placement, `NNAPI_FLAG_CPU_DISABLED`, partition count and data transfer, then
compare latency, power and memory with XNNPACK.

### iOS policy

Compare CPU, XNNPACK, CoreML, and CoreML/XNNPACK priority combinations where the
runtime allows it. CoreML is not an "ANE EP": `MLComputeUnits` selects
CPU/GPU/ANE, and operator support still decides which nodes run on CoreML.

Measure `CPUAndNeuralEngine` and `ALL`, `MLProgram` versus the default
`NeuralNetwork`, and the effect of static input shapes on partitioning. Even an
ANE-only setting does not guarantee the whole graph runs on ANE.

### Model/EP matrix

No model gets a permanent EP label before measurement.

| Model class | XNNPACK | QNN HTP | NNAPI | CoreML |
| --- | --- | --- | --- | --- |
| YOLO detection | Primary | Primary | Evaluate | Primary |
| YOLO segmentation | Primary | Evaluate | Evaluate | Evaluate |
| BlazeFace | Primary | Primary | Evaluate | Primary |
| MoveNet | Primary | Evaluate | Evaluate | Evaluate |
| PaddleOCR detection | Primary | Evaluate | Evaluate | Evaluate |
| PaddleOCR recognition | Primary | Evaluate | Evaluate | Evaluate |
| Image embedding | Primary | Defer | Evaluate | Primary |
| Face recognition | Primary | Defer | Evaluate | Primary |

"Primary" means invest validation first, not proven faster.

### Metrics and method

Use the same models, inputs and harness across EPs. Measure session creation,
first inference, warmup mean, P50/P95, CPU utilisation, peak memory, partition
and fallback, output error (FP16/INT8), and power. Report preprocess, inference
and postprocess separately; otherwise OCR image conversion and DB postprocessing
hide EP gains.

### Support tiers

- **Supported** — build, load, inference and real-device tests pass.
- **Experimental** — path works, device coverage or performance is insufficient.
- **Not recommended** — no measured gain, or compatibility/maintenance cost is
  not justified.

Record a negative NNAPI conclusion even if it never ships. P6 needs the
evidence.

## Ordering

P5-C starts first and can run in parallel with P5-A: the frame contract is
cheap and hard to reverse. P5-A follows, then P5-B; P5-D runs alongside A–E and gates
the end of Phase 5. P5-E starts once P5-A/B are stable because EP evaluation
depends on a fixed invocation and batch contract, and it is the long pole.

## Out of scope

- A unified model object or a shared detector/OCR/segmenter/embedding engine.
- Camera capture, platform lock management and an end-to-end camera pipeline.
- Exposing every EP ONNX Runtime can compile as a public option.
- New detection or embedding models.
