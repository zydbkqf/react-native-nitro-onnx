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

### Initial Android attempt (SM8750, Android 17, superseded)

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

### Android device results (2026-12-04)

The patched APK now runs to `DONE` on the SM8750 phone (Redmi `M786BC`,
Android 17 / SDK 37, soc_id 618, page size 4096). The report is captured at
`build-core-ort/logs/epbench-qnn-final.txt`; the APK is
`build-core-ort/qnn-test/epbench-qnn-xnnpack-1.28.2-v79.apk`
(SHA-256 `9e9f71558b20094cb280938b7c4c1a0dd89c59e4e0795d7c3ccdd7cb36eba327`).

**QNN works.** `qnn`, `qnn-v79` and `qnn-v79-soc69` all create an HTP device and
offload nodes; `qnn-v79` and `qnn-v79-soc69` produce the same results as the
auto-detect path. The first session pays 1.5–1.8 s of HTP graph preparation, then
steady-state inference is single-digit milliseconds:

| model | CPU mean | QNN mean | ratio |
| --- | ---: | ---: | ---: |
| yolov8n | 77.47 ms | 4.81 ms | 16.1× |
| yolov8n-seg | 119.87 ms | 4.79 ms | 25.0× |
| yolov8n-int8 | 28.28 ms | 2.13 ms | 13.3× |
| yolov8n-seg-int8 | 36.61 ms | 2.41 ms | 15.2× |
| face | 9.36 ms | 1.24 ms | 7.5× |
| face-int8 | 12.94 ms | 1.01 ms | 12.8× |
| blazeface | 1.85 ms | 0.62 ms | 3.0× |
| movenet | 8.69 ms | 1.68 ms | 5.2× |
| ocr-det-int8 | 69.12 ms | 13.15 ms | 5.3× |
| ocr-rec-int8 | 15.29 ms | 5.93 ms | 2.6× |

QNN checksums differ from CPU. Float graphs run as FP16 on HTP, and QDQ int8
graphs use QNN's own quantization; these rows are performance evidence, not
accuracy evidence. `ocr-det` (float) shows no QNN gain (78.94 ms vs 74.83 ms)
and the same checksum, so that graph is effectively CPU fallback. `ocr-rec`
(float) fails on QNN with a `Reshape` shape mismatch (`{1,120,1,40}` requested
as `{1,120,1}`), which is an ORT/QNN partition-boundary bug, not a device
failure. `ocr-rec-int8` runs but `XNNPACK` still fails to initialize:
`xnn_create_softmax_nc_qu8 failed. Status:4`.

**XNNPACK is not a win on this phone.** It is usually 1.3–3× slower than CPU:
`yolov8n` 117.05 ms vs 77.47 ms, `yolov8n-seg` 353.30 ms vs 119.87 ms,
`face` 30.86 ms vs 9.36 ms, `ocr-det-int8` 261.24 ms vs 69.12 ms. The only
slightly faster row is `face-int8` (11.51 ms vs 12.94 ms). XNNPACK should stay
available as an EP but must not be promoted as a default accelerator.

The original `QNN_DEVICE_ERROR_INVALID_CONFIG` was **not** an ORT config or V79
issue. A QNN C probe calling `QnnDevice_create` succeeds from `adb shell` but
fails under the app UID with the same error. `qnn-platform-validator` under the
app UID reports `Missing shared libraries: libadsprpc.so, libcdsprpc.so`. The
app linker namespace does not expose the vendor FastRPC libraries; QNN reaches
`libQnnHtp.so`, then fails when it tries to open the DSP transport. Bundling
`libcdsprpc.so` plus its transitive vendor dependencies into the APK makes
device creation succeed. Do not also call `System.loadLibrary("adsprpc")`:
loading both `libadsprpc.so` and `libcdsprpc.so` creates two `libxdsprpc`
instances and QNN aborts with "Only 1 allowed". Let `libQnnHtp.so` load the one
FastRPC library it needs.

`libQnnHtpPrepare.so` and all HTP skeletons are still packaged because the test
APK must run on unknown phones. For a product APK, bundle only the FastRPC
libraries actually needed by the target device family and keep the QAIRT 2.40
`libQnnHtp*.so` set.

### Android 10 PDA results (MT6765, 2026-12-04)

A second device was tested because warehouse PDAs are a significant consumer of
this package: `k62v1_6c`, MediaTek MT6765, Android 10 / SDK 29, arm64-v8a. The
APK was built from the standard `onnxruntime-android:1.29.0` AAR, because no
1.28.2 standard AAR is published; this is a capability probe, not the product
1.28.2 build. The report is `build-core-ort/logs/epbench-pda-android10.txt`; the
APK is `build-core-ort/qnn-test/epbench-pda-android10-1.29.0.apk`
(SHA-256 `1f5284f817d3044e46df75194a23dbbbbdc062d6778a99cf9b47a787201ce566`).

`getAvailableProviders()` returns `[CPU, NNAPI, XNNPACK, WEBGPU]`. Both NNAPI
and XNNPACK run, but neither accelerates:

The source-rebuilt plain arm64 library (`REUSE_ORT=0`, ORT 1.28.2 with
`--use_nnapi --use_xnnpack`, SHA-256
`8bd5c054a998059a4c9b35dcb3ca9298e86322cb1ff7965c9b5ded4ade763331`) was then
checked on the same PDA. It reports
`[NnapiExecutionProvider, XnnpackExecutionProvider, CPUExecutionProvider]`, and
both `CreateSession` calls succeed on `yolov8n.onnx`; see
`build-core-ort/logs/ort-plain-nnapi-xnnpack-probe.txt`. That verifies the build
script's arm64 flags; the timing table below still belongs to the 1.29.0
capability probe.

| model | CPU | XNNPACK | NNAPI |
| --- | ---: | ---: | ---: |
| yolov8n | 715.72 ms | 1113.07 ms | 3538.76 ms |
| yolov8n-seg | 909.23 ms | 1546.72 ms | 5748.29 ms |
| face | 72.98 ms | 176.91 ms | 1498.29 ms |
| movenet | 65.47 ms | 114.86 ms | 466.25 ms |
| blazeface | 12.79 ms | 20.02 ms | 115.90 ms |
| ocr-det | 749.36 ms | 716.82 ms | 717.59 ms |
| ocr-rec | 194.52 ms | 202.41 ms | 187.22 ms |

NNAPI is 3–7× slower on every model that matters, consistent with the Android
10 reference/CPU path rather than a working NPU driver. XNNPACK is also slower
except for `face-int8` (89.53 ms vs 93.26 ms) and a marginal `ocr-det` win.
NNAPI additionally rejects most QDQ int8 graphs with `unsupported quantized
type: 2` (`yolov8n-int8`, `yolov8n-seg-int8`, `movenet-int8`, `face-int8`) and
runs `ocr-det-int8` at 6240.61 ms vs 491.76 ms on CPU. XNNPACK still fails on
`ocr-rec-int8` with the same `xnn_create_softmax_nc_qu8` error.

Conclusion for warehouse PDAs: keep CPU as the only default EP. Do not enable
XNNPACK or NNAPI on this class of device. The fact that both providers load is
not evidence of acceleration.

### Conclusions (current evidence only)

| Provider | Status | Reason |
| --- | --- | --- |
| CPU | Supported | works on both platforms; baseline |
| CoreML | Experimental | strong on YOLO det/seg and face; slower on BlazeFace/OCR; large memory and accuracy drift on some graphs |
| XNNPACK | Experimental | runs on Android and iOS; slower than CPU on SM8750, MT6765 PDA and iOS; only `face-int8` is marginally faster |
| QNN HTP | Experimental | V79 HTP works with QAIRT 2.40 and patched 1.28.2; big wins on YOLO/face/int8; OCR det/rec still have fallback and reshape issues; accuracy not yet validated |
| NNAPI | Not a default EP | standard AAR exposes NNAPI, but it is 3–7× slower than CPU on the MT6765 PDA and rejects most QDQ int8 graphs; the custom QNN build does not link it |

QNN is no longer blocked. The remaining gates are per-model partition quality
and accuracy, not device creation. These are development-machine numbers, not a
release qualification. Android and iOS thermal/power measurements remain the
gate for promoting any accelerator to Supported.

