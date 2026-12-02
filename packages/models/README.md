# @react-native-nitro-onnx/models

The model task layer. It knows what a model is, what pixels it wants, and what
its outputs mean. It does not know about ONNX Runtime and it does not own image
processing.

## Why this is a separate package

Vision is ORT-free on purpose: its pod and SwiftPM product resolve without the
runtime, so an app that only decodes and resizes images does not link ONNX
Runtime, CoreML or Accelerate. A model runner cannot live there without breaking
that. So the task layer sits above it:

```
models        task config, model adaptation, classification and detection decode, NMS
  ↓
integration   runOnImage: plan + session.run in one C++ call
  ↓
vision        preprocessing and geometry (no ORT)
  ↓
core-common   Tensor / TensorView / NativeResult
```

Rules that hold the boundary in place:

- Vision knows nothing about models, labels, boxes or NMS, and does not link ORT.
- Models may read Vision geometry and options, and may hold CoreCommon tensors.
- Inference goes through `integration::runOnImage` / `session::NativeSession`;
  models never names an `Ort::Value` or `Ort::Session` type.
- A model's output decode is a free function over `(core::Tensor, geometry,
  options)`, so it is unit-testable with hand-built float arrays and no model file.

## What exists today

`ModelPreprocess` — target extent, resize mode, interpolation, layout, letterbox
pad value and normalisation — plus `preprocessOptionsOf()` and `describe()`.
That is the whole statement a model makes about pixels; the tensor shape is
derived from the extent and layout instead of being written down twice.

`preprocessOptionsOf()` refuses a non-zero pad value with
`UnsupportedOperation` because `PreprocessOptions` cannot express one yet. The
fused kernel and the 8-bit staging path both pad with 0 today, which is not what
a YOLO model was trained on; P3-1 threads `padValue` through both, and the
refusal disappears with it. Until then the failure is loud rather than a silent
pixel difference.

No decode functions yet. `classify()` arrives with the classification smoke test
(P3-2), `detectYolo()` with the detection contract (P3-3). Detection is what
defines this layer's shape; classification only proves the chain (load →
preprocess → run → read output → labels) works.

## Coordinate contract

`Detection.box` is in the coordinate space of the `ImageView` handed to
`PreprocessPlan`, restored through `ImageGeometry::mapBoxToSource()`. If the
caller applied `Orientation::Apply` before preprocessing, that space is the
rotated buffer, not the file's original pixels. `mapBoxToSource()` undoes the
plan's crop and letterbox; it does not undo EXIF rotation, and it should not try:
the caller may well have handed us a camera frame or an already-rotated bitmap.

## Building

```
cmake -S packages/models -B /tmp/build-models -DNITRO_ONNX_MODELS_BUILD_TESTS=ON
cmake --build /tmp/build-models
ctest --test-dir /tmp/build-models
```

The tests need neither ONNX Runtime nor a model file: they check the translation
into `PreprocessOptions` and the diagnostics line. End-to-end checks against real
models are gated on `NITRO_ONNX_TEST_MODEL`, the same env-var pattern
`packages/integration` uses, and the model files stay outside the repository.
