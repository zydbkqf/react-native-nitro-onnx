# Android EP benchmark — QNN / XNNPACK / NNAPI

A self-contained arm64 APK that measures CPU, XNNPACK, QNN HTP and NNAPI on a
borrowed Snapdragon phone. Models and QNN libraries are inside the APK; no
`adb push`, no model download, no app build on the device.

> The current QNN AAR exposes only CPU and QNN. XNNPACK and NNAPI are not
> compiled into this artifact; their rows stay unavailable until a separate ORT
> build is supplied.

## Artifact

- APK: `~/Downloads/epbench-arm64.apk` (174 MB, arm64-v8a only)
- SHA-256: `0fe129488bda442f8f14a7124a8699464913a1b93138c16043779307ade7f70b`
- Package: `com.epbench`
- Min Android 8.0 (API 26), target API 35
- Installed footprint ~400 MB because `libQnnHtpPrepare.so` and every HTP
  skeleton (V68/V69/V73/V75/V79/V81/V85) are bundled to cover unknown phones.

Rebuild from source at `build-core-ort/qnn-test/EpBench1282` with
`./gradlew assembleDebug` if the model list changes. The product test app uses
the local `libs/qnn-1282.aar`, whose `libonnxruntime.so` is the patched 1.28.2
build from `build-core-ort/onnxruntime/build/qnn/Release/`. Dependencies: `onnxruntime-android-qnn:1.29.0` and
`qnn-runtime:2.42.0` from Maven Central.

> This APK is an exploratory benchmark build. The repository runtime packages
> remain pinned to ONNX Runtime 1.28.2 (sherpa-onnx v2.0.3); do not treat the
> 1.29.0 AAR result as a product runtime result.

## QNN SDK baseline

Use QAIRT **2.40.0.251030** for every product-path QNN run:

- sherpa's published QNN context binaries are generated with 2.40.0.251030;
- `packages/runtime-android-qnn` 1.28.2 is compiled against QNN API 2.30,
  which is the interface exposed by QAIRT 2.40.0;
- `~/Projects/qairt` is that SDK, and `~/Projects/qairt2.42` is only an earlier
  exploratory attempt. Do not package 2.42 libraries into product APKs.

The product-path APK is `build-core-ort/qnn-test/epbench-qnn-xnnpack-1.28.2-v79.apk`
(SHA-256 `66ddc13f0730870267ab2f84226da5f3ae698a08cd0386f697524bde9ec29535`):
it pairs the patched 1.28.2 `libonnxruntime.so` (QNN + XNNPACK) with QAIRT 2.40.0.251030.
The `~/Downloads/epbench-arm64.apk` artifact above is the older 1.29.0 +
`qnn-runtime:2.42.0` experiment and is kept only for comparison. Test source,
build notes and pass criteria are in `build-core-ort/qnn-test/README.md`.

## Phone requirements

- Snapdragon SoC with Hexagon NPU. QNN HTP will fail on non-Qualcomm devices;
  the APK records that as an error and continues with CPU/XNNPACK/NNAPI.
- arm64-v8a, USB debugging on, ~1 GB free during install.
- Unlock the phone once to approve the "Allow USB debugging" prompt; keep it
  unlocked and awake while the app runs. The app sets FLAG_KEEP_SCREEN_ON, but
  it cannot bypass the keyguard.

## Run

```sh
adb install -r build-core-ort/qnn-test/epbench-qnn-xnnpack-1.28.2-v79.apk
adb shell am force-stop com.epbench
adb logcat -c
adb shell am start -n com.epbench/.MainActivity
adb logcat -s EPBENCH:I onnxruntime:W
```

The app runs every model/provider pair sequentially. Wait for `DONE`, then pull
the report:

```sh
adb shell cat /sdcard/Android/data/com.epbench/files/epbench.txt
```

Or use the wrapper:

```sh
packages/vision/tools/run-epbench.sh ~/Downloads/epbench-arm64.apk
```

## Models in the APK

| name | asset | input |
| --- | --- | --- |
| yolov8n | yolov8n.onnx | 1,3,640,640 |
| yolov8n-seg | yolov8n-seg.onnx | 1,3,640,640 |
| blazeface | blazeface.onnx | 1,128,128,3 |
| movenet | movenet_float.onnx | 1,192,192,3 |
| ocr-det | ch_PP-OCRv4_det_mobile.onnx | 1,3,640,640 |
| ocr-rec | ch_PP-OCRv4_rec_mobile.onnx | 1,3,48,320 |
| face | w600k_mbf.onnx | 1,3,112,112 |
| yolov8n-int8 | yolov8n_int8.onnx | 1,3,640,640 |
| yolov8n-seg-int8 | yolov8n-seg_int8.onnx | 1,3,640,640 |
| blazeface-int8 | blazeface_int8.onnx | 1,128,128,3 |
| movenet-int8 | movenet_int8.onnx | 1,192,192,3 |
| ocr-det-int8 | ocr-det_int8.onnx | 1,3,640,640 |
| ocr-rec-int8 | ocr-rec_int8.onnx | 1,3,48,320 |
| face-int8 | face_int8.onnx | 1,3,112,112 |

Each model is tried on the providers it supports: CPU, XNNPACK, QNN, plus NNAPI
where the graph is likely compatible. `coreml` is listed only for the face model
and will simply error on Android; ignore that line.

## What to look for

- `provider list=` — whether XNNPACK / NNAPI / QNN are compiled into this build.
- `status=OK create_ms= first_ms= mean_ms= p50_ms= p95_ms= checksum=`
- QNN-specific warnings from `onnxruntime:W`: unsupported nodes, HTP graph
  fallback, or `QNNExecutionProvider` initialization failure. A float model may
  load on QNN but leave most nodes on CPU; that is `Experimental`, not a win.
- `checksum` differences between providers on the same model. Same input,
  different math: a large gap means a correctness check is required before
  calling the EP equivalent.

## int8 variants — provenance

There is no official prebuilt int8 ONNX for most of these models. Ultralytics
ships an int8 ONNX *exporter* but no downloadable int8 file; PaddleOCR publishes
float inference models (int8 needs PaddleSlim/QAT); MediaPipe publishes int8
TFLite for BlazeFace/MoveNet, not ONNX; InsightFace's `w600k_mbf` is float only.

The `*-int8` assets are therefore **derived, not official**:

- source graph: the same float ONNX measured above;
- dynamic dimensions pinned to 1 and OCR det/rec to fixed 640×640 / 48×320;
- opset upgraded to 13 where needed;
- ORT static QDQ quantization, per-channel, QUInt8 activations / QInt8 weights;
- calibration: 8 random inputs, **no representative dataset and no accuracy
  validation**. Treat the numbers as latency/partition evidence only.

If a model fails to load or QNN falls back, that is a real result about this
derived graph, not a verdict on the official float model.

## Notes

- Float and int8 models are both included; QNN HTP prefers the QDQ graphs, so
  compare `model=...` float vs `model=...-int8` on the same provider.
- If the log shows heavy CPU fallback on a float model, that is expected; use
  the int8 run to see whether HTP partitioning improves.
- The APK is debug-signed; it is for evaluation only, not distribution.
- To add a model: drop it in `/tmp/EpBench/app/src/main/assets`, add a `Model`
  entry with its concrete input shape, rebuild, reinstall.
