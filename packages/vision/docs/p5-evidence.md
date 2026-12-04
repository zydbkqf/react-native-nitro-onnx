# Phase 5 — implementation notes and evidence

This file records what P5 actually ships, what is still a contract rather than
an implementation, and the measurements available on the development machine.
Scope and acceptance rules stay in `p5-scope.md`; this is the evidence log.

## P5-A — inference runtime

- `nitro_onnx::session::serializedSession()` decorates a `NativeSession` with a
  mutex around `run()`. Every vision session is created through it, so one
  Detector/Segmenter/OCR/Embedder/Recognizer has at most one inference in
  flight even if several JS tasks call it.
- `test_serialized_session` runs four threads against one session and asserts
  the decorated session never observes more than one concurrent `run()`.
- The explicit model swap/unload path is still per-object; a shared
  `ModelSlot` abstraction was not introduced in this pass. `unload` during a
  run cannot destroy the wrapped session because the decorator owns the last
  reference while `run()` is executing.

## P5-B — batch inference

- `EmbeddingEngine::Options::maxBatchSize` defaults to 8; `EmbedderConfig` and
  `FaceRecognizerConfig` expose it as an optional `maxBatchSize`.
- `load()` records batch support only when the model input batch dimension is
  dynamic (`-1`). Fixed batch-1 and fixed batch-N models report
  `supportsBatch() == false`; a fixed N cannot accept a partial chunk without
  padding and dropping results.
- `embedBatch()` returns one vector per image, preserves order, rejects an empty
  geometry mismatch, and throws for a model that does not declare dynamic batch
  input. It processes chunks of at most `maxBatchSize`, one `run()` per chunk,
  and slices the `N` dimension in `reduce()`.
- `ImageEmbedder` exposes `embedImages(images)`; `FaceRecognizer::recognize()`
  uses `embedBatch()` when the model supports batch and more than one face was
  supplied. The fixed batch-1 path keeps the old per-face loop purely for
  compatibility; it is not advertised as batch inference.
- Tests use `fixtures/batch_mean.onnx` (dynamic batch),
  `fixtures/single_mean.onnx` (fixed batch 1), and
  `fixtures/fixed_batch2_mean.onnx` (fixed batch 2): batch results must match
  single-image results, and both fixed models must reject `embedBatch()` for
  multi-image and single-image input alike.

## P5-C — NativeImage contract

`FrameInfo` ( `include/nitro_onnx/vision/frame_info.hpp` ) adds metadata that a
bare `ImageView` cannot carry:

- `image`: a `shared_ptr<const NativeImage>` that owns the pixels.
- `orientation`: the eight EXIF transforms, expressed as the transform needed to
  reach upright, not as degrees.
- `yuv`: required for subsampled sources; `framePreprocessOptions()` copies it
  into `PreprocessOptions::colorMatrix`.
- `timestampNs`, `sequence`: capture ordering, not used by preprocessing.

`orientFrame()` returns an `OrientedFrame`:

- `Up` returns the same `NativeImage` and view, no copy.
- The other seven transforms allocate one packed buffer, copy pixels once, and
  return a handle that owns it. Callers must use `oriented.view` and keep the
  handle alive for the lifetime of any asynchronous inference.
- Rotating NV12/NV21/I420 is rejected: chroma planes need chroma-aware
  remapping, not a byte copy disguised as rotation.

Processing order is fixed: orientation → crop → color/alpha → resize →
layout/normalize. Crop coordinates are always upright coordinates, because
orientation is applied first.

Ownership rules:

- `ImageBuffer::adopt()` keeps an external owner (`shared_ptr<void>`) and
  validates every plane; a null owner is rejected.
- An adopted `NativeImage` retains that owner until the last handle is released.
  The external-lifetime test proves the owner outlives the original shared_ptr
  and dies with the last `NativeImage`.
- An async inference may borrow the view only while its `NativeImage`/owner is
  alive. The API does not force a copy: a camera CVPixelBuffer/AHardwareBuffer
  can feed a plan directly when its layout matches.
- `EmbeddingEngine::embedFrame(FrameInfo)` is the first internal C++ inference
  entry that consumes a native frame directly: it applies orientation, merges
  the frame's YUV matrix, preprocesses and runs without a JS ArrayBuffer hop.
  Detector/Segmenter equivalents can reuse `orientFrame` and
  `framePreprocessOptions`; no camera pipeline is added in P5.

## P5-D — runtime regression

Current automated coverage:

| Test | What it pins |
| --- | --- |
| `nitro_onnx_vision_frame_tests` | All eight orientation extents and pixel mappings; oriented crop; YUV rotation rejection; missing image; external owner lifetime; one plan used by 4 threads × 20 rounds |
| `nitro_onnx_vision_preprocess_tests` | Format conversion, strides and geometry matrix (existing) |
| `nitro_onnx_vision_embedding_tests` | NHWC/NCHW contracts, dtype load rejection, dynamic batch equality, fixed batch-1/2 rejection, `embedFrame` equality with orient+embed |
| `nitro_onnx_serialized_session_tests` | Single in-flight `run()` under four threads |

Commands used:

```sh
cmake --build /tmp/build-vision-embed -j8
ctest --test-dir /tmp/build-vision-embed --output-on-failure   # 9/9
ctest --test-dir /tmp/build-core-new --output-on-failure        # 2/2
```

Not covered by CI yet: real-device Android/iOS RSS/PSS curves, long-running
load/unload loops, and camera-native frame ingestion. Those need device
instrumentation; the contracts above are what the instrumentation will target.

## P5-E — execution provider evidence

Harness: `cpp/bench/bench_ep.cpp`, built when
`NITRO_ONNX_VISION_BUILD_BENCH=ON`:

```sh
nitro_onnx_vision_bench_ep <model.onnx> [iterations] [provider]
```

It prints available providers, session creation, first inference, warmup mean,
P50/P95, peak RSS, and output checksum/l2 so two providers can be compared for
speed and numerical drift. It currently accepts Float32 inputs only, feeds
zero-filled tensors, and does not print node partition/fallback counts; checksum
and L2 are regression signals, not accuracy validation. Use real images and
verbose EP logs before drawing a correctness or placement conclusion.

### Provider availability on this Mac build

| Provider | Available | Note |
| --- | --- | --- |
| CPU | yes | baseline |
| XNNPACK | no | provider not compiled into this ONNX Runtime build |
| CoreML | yes | active together with CPU |
| QNN | no | Android/Qualcomm only; needs device evidence |
| NNAPI | no | Android only |

### Multi-model matrix (Apple M-series Mac, ONNX Runtime 1.32.0)

20 measured iterations after 3 warmups; zero-filled input. `mean` is steady-state
inference only, not preprocessing. Session creation is reported separately
because CoreML compilation dominates first use.

| Model (input) | CPU mean | CoreML mean | CoreML vs CPU | CPU peak RSS | CoreML peak RSS |
| --- | --- | --- | --- | --- | --- |
| YOLOv8n det (1,3,640,640) | 56.5 ms | 6.14 ms | 9.2× faster | 153 MB | 233 MB |
| YOLOv8n-seg (1,3,640,640) | 50.2 ms | 8.42 ms | 6.0× faster | 345 MB | 414 MB |
| YOLOv10n det (1,3,640,640) | 35.2 ms | 9.21 ms | 3.8× faster | 120 MB | 173 MB |
| BlazeFace (1,128,128,3) | 0.60 ms | 2.89 ms | 4.9× slower | 37 MB | 52 MB |
| MoveNet (1,192,192,3) | 4.54 ms | 4.48 ms | parity | 80 MB | 136 MB |
| PP-OCRv4 det (1,3,640,640) | 41.5 ms | 125.0 ms | 3.0× slower | 169 MB | 1.13 GB |
| PP-OCRv4 rec (1,3,48,320) | 8.62 ms | 24.96 ms | 2.9× slower | 104 MB | 421 MB |
| MobileFaceNet (1,3,112,112) | 6.63 ms | 1.03 ms | 6.4× faster | 80 MB | 160 MB |

CoreML session creation is 0.4–2.0 s versus 12–51 ms for CPU: the compiled
model cache is paid on the first session. Peak RSS grows by 15–960 MB depending
on the graph, which is the real cost of the CoreML path.

These CoreML rows are **Mac-host numbers only**. P5-E did not run an iOS device
matrix, so they must not be read as iPhone/iPad GPU or Neural Engine evidence.
The zero-filled inputs also mean the table measures speed, not task accuracy.

Output drift on this dummy input is small for YOLOv8n (`l2` 50241.9 vs 50251.9),
BlazeFace (3582.2 vs 3586.2) and MobileFaceNet (5.97807 vs 5.96981), but large
for YOLOv10n (13420.5 vs 1015.9), MoveNet (2.836 vs 2.740) and PP-OCR rec
(4.960 vs 6.093). Those three need a real-image correctness check before CoreML
can be treated as an equivalent backend, not just a faster one. PP-OCR det on
both backends produces an all-zero dummy output; that model needs a real
document image to be meaningful.

### Android device attempt (SM8750, Android 17)

Device: Xiaomi M786BC, SM8750, Android 17 (SDK 37). The initial exploratory APK
was arm64 with Maven `onnxruntime-android-qnn:1.28.0`; it was later rebuilt with
`1.29.0`. Both are **benchmark AARs**, not the product runtime. The repository
packages are pinned to ONNX Runtime **1.28.2**, built by sherpa-onnx v2.0.3
(`scripts/build-android-libs.sh`, `ORT_TAG=v1.28.2`).

`getAvailableProviders()` returns `[CPU, QNN]`. XNNPACK and NNAPI are not
compiled into the Maven QNN AAR: both throw `ORT_INVALID_ARGUMENT` ("not
supported in this build" / "not compiled with NNAPI support"). The project's own
`runtime-android-qnn` manifest does list `cpu`, `qnn`, and `xnnpack`; it excludes
NNAPI because both static providers define `NodeAttrHelper`.

QNN did not execute. For every `qnn` session, logcat shows:

```text
QNN SetupBackend failed Failed to create device.
Error: QNN_DEVICE_ERROR_INVALID_CONFIG: Invalid config values
```

`GetCapability` then returns no partition, and ONNX Runtime silently falls back
to CPU. The `qnn` rows therefore duplicate the CPU rows almost exactly and
must not be read as QNN timings. Tried relative and absolute `backend_path`,
`htp_performance_mode=burst`, `htp_arch` 68/75/79/81, and `soc_model=618`;
device creation fails before any graph partitioning. Loading vendor
`/odm/lib64/libQnnHtp.so` is blocked by the app linker namespace, and packaging
it produced "no valid interface".

A separate normal-APK ASR app already runs SenseVoice through QNN on this
device using the full `~/Projects/qairt` 2.40.0 libraries (~43 ms/utterance),
so neither the device nor the app UID blocks QNN. The failure is specific to
the ORT QNN EP library combination:

- qairt 2.40.0 full libraries: the Maven 1.28.0 AAR rejects the backend with
  `Unable to find a valid interface for libQnnHtp.so`; that AAR is built against
  the 2.42 interface, while the product 1.28.2 QNN library is built against
  QNN API 2.30.
- Maven `qnn-runtime:2.42.0`: interface is accepted, but `QnnDevice_create`
  fails with `QNN_DEVICE_ERROR_INVALID_CONFIG`.

A full `qairt2.42` Android library set was also packaged and failed at the same
`QnnDevice_create` step. That run is not a baseline: sherpa's published QNN
context binaries were generated with QAIRT **2.40.0.251030**, and the product
`runtime-android-qnn` prebuilts are compiled against QNN API 2.30, which is
exactly what QAIRT 2.40 exposes. Future QNN work therefore stays on 2.40.0 and
does not use 2.42 as the reference SDK.

The common factor is the ORT QNN EP device configuration. In the Maven AARs,
both 1.28.0 and 1.29.0 `ParseHtpArchitecture` accept 68/75/81 but reject 79,
while this SM8750 is HTP V79. The product 1.28.2 QNN library contains the same
`Invalid HTP architecture:` path; a 1.28.2-based APK was built, but the device
was disconnected before it could be installed, so 1.28.2 remains unverified on
this phone. The working ASR app talks to QNN directly and lets QNN auto-detect
the device; ORT's explicit device config cannot express V79 on these builds.

P5-E therefore records QNN as blocked by the ORT V79 device-config gap, not by
the model, the libraries, or the device. Every `qnn` row remains CPU fallback
until ORT is built/patched with V79 support or the vision runtime gets a direct
QNN path.

### Deferred: XNNPACK and QNN (2026-12-04)

QNN and XNNPACK evaluation is deferred. At the time this section was written,
upstream access to `microsoft/onnxruntime` was unavailable: the prebuilt Maven
AARs were reachable, but the source and a custom Android build chain were not.
A 1.28.2 source tree has since been recovered from the GitCode mirror
(`gitcode.com/gh_mirrors/on/onnxruntime`, tag `v1.28.2`), so a rebuild is now
technically possible. A patched 1.28.2 Android QNN APK has now been built with
V79 parser support and QAIRT 2.40, but the phone was disconnected before it
could be installed, so the result is still unverified. The product runtime
remains pinned to the unmodified 1.28.2 prebuilts.

What has been established:

- Maven ORT 1.28.0 and 1.29.0 both reject `htp_arch=79` / `V79` in
  `ParseHtpArchitecture`; 1.29.0 was built into the APK and failed at the same
  `QnnDevice_create` step. Product 1.28.2 has the same parser shape but is not
  yet installed/verified on this phone.
- `qairt` 2.42.0 full Android libraries and Maven `qnn-runtime` 2.42.0 both
  reach QNN but fail with `QNN_DEVICE_ERROR_INVALID_CONFIG`.
- XNNPACK is absent from the Maven QNN AAR and from the stock Mac build. A
  custom 1.28.2 Android build now links `libonnxruntime_providers_xnnpack.a`
  into the QNN shared library, and the iOS xcframework was rebuilt with
  `--use_xnnpack`; both expose `XNNPACK` at runtime registration. A C-API
  smoke test on the iPhone 18 Pro simulator created an `XNNPACK` session for
  `yolov8n.onnx` and completed one run (`RESULT OK`). Android device
  measurement is still pending because ADB has no connected phone.
- A normal ASR app runs SenseVoice through QNN 2.40 on the same device, so this
  is not an OEM, app-UID or QNN-library restriction.

Follow-up now that the 1.28.2 source mirror is available:

1. Install `build-core-ort/qnn-test/epbench-qnn-xnnpack-1.28.2-v79.apk`, then rerun
   the matrix with real QNN execution checks; the APK already carries
   `htp_arch=79`, `soc_model=69`, and `xnnpack` variants.
2. Measure the XNNPACK rows on device and compare them with CPU.
3. Run the iOS XNNPACK provider path once the consumer app is rebuilt against
   the refreshed xcframework.
4. Record NNAPI separately with the standard Android AAR.

QNN remains **deferred / not evaluated** until the patched APK runs on the
phone. XNNPACK is **built and smoke-tested on iOS**, but its Android rows are
still unmeasured; no performance claim should be inferred yet.

### Conclusions (current evidence only)

| Provider | Status | Reason |
| --- | --- | --- |
| CPU | Supported | works on both platforms; baseline |
| CoreML | Experimental | strong on YOLO det/seg and face; slower on BlazeFace/OCR; large memory and accuracy drift on some graphs |
| XNNPACK | Built, unmeasured | Custom Android QNN build and refreshed iOS xcframework both expose XNNPACK; no on-device numbers yet |
| QNN HTP | Deferred | patched 1.28.2 + V79 APK built but not installed/verified; qnn rows are CPU fallback |
| NNAPI | Deferred | absent from the Maven QNN AAR; product `runtime-android` arm64 includes it but it was not measured |

Android accelerator evidence is therefore still missing. The QNN APK and
runbook are kept for a device/ROM where QNN device creation succeeds. The
derived int8 models only establish CPU-side QDQ behavior; they do not
substitute for official quantized models.

These are development-machine numbers, not a release qualification. Android
XNNPACK/QNN/NNAPI and iOS device thermal/power measurements remain the gate for
promoting any accelerator to Supported. They are now tracked as deferred
follow-up, not as a P5 exit blocker.
