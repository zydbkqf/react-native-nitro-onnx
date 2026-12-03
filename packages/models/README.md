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
- Composition goes the other way: `integration` depends on `models`, not
  `models` on `integration`, so the task layer's own tests stay ORT-free.
- A model's output decode is a free function over `(core::TensorView, geometry,
  options)`, so it is unit-testable with hand-built float arrays and no model file.
  `TensorView`, not `Tensor`: Tensor is core's ORT-wrapped handle, TensorView is
  the borrowed description in core-common.

## What exists today

`ModelPreprocess` — target extent, resize mode, interpolation, layout, letterbox
pad value and normalisation — plus `preprocessOptionsOf()` and `describe()`.
That is the whole statement a model makes about pixels; the tensor shape is
derived from the extent and layout instead of being written down twice.

`padValue` is carried through to both `PreprocessOptions` and the fused kernel's
pad pixel, so a letterboxed model sees 114 rather than 0. `ModelPreprocess`
defaults to 114 because that is the Ultralytics convention this layer exists to
serve; `PreprocessOptions` keeps 0, since Vision has no business assuming a
training convention.

`classify(output, labels)` — softmax (explicit, because exports disagree about
whether they baked it in), `topK`, stable ties. `detectYolo(output, geometry,
options)` — Float32 rank-3 `[1, C, A]` raw output or `[1, A, C]` transposed, and
end-to-end `[1, N, 6]` output. Raw layout is detected by taking the smaller axis
as the channel axis, which only holds while anchors outnumber channels (fine at
640 input, wrong at 32); equal axes are rejected instead of guessed. Raw outputs are decoded with max-class scoring
(no objectness), thresholded, suppressed per class, mapped back through the
geometry and clipped to the source. End-to-end outputs are not suppressed again
(a second pass would delete real boxes); they are still sorted by score and capped. Both paths return
at most `maxDetections`, best score first.

Decoder outputs take a `core::TensorView` you build from whatever you have — a
`TensorBuffer`, a `core::Tensor`, a plain array — so the layer needs no runtime.

`models` owns the decode, not the composition. `integration::runOnImageDetect`
(see that package) is the end-to-end entry: it runs `runOnImage`, borrows the
output, and decodes with the pipeline's geometry.

## What a second model proved

YOLOv10n (`[1, 300, 6]`, NMS-free) and YOLO11n (`[1, 84, 8400]`, raw) are both
driven by the same `detectYolo` with one flag between them. That is the whole
reason there is no `Detector` / `ModelRunner` / `InferencePipeline` class: the
two real contracts in hand differ by a boolean, not by an interface, and
inventing one now would freeze a shape around whichever model arrived first.

The check that matters is numeric, not structural: on a 640x640 synthetic frame,
`detectYolo`'s best box for YOLO11n is `214.6, 211.7, 395.4, 437.6` with score
`0.001091`, class 0 — identical to a numpy reference that decodes the same
ONNX output with the same rules. For YOLOv10n the end-to-end box
`197.9, 197.4, 444.0, 439.9` matches ONNX Runtime's own output the same way.

A third model with objectness (the YOLOv5 five-column head) has no export on
disk here and is not invented to fit; when one arrives, `Detector` can be
reconsidered with three contracts instead of two.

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

The tests need neither ONNX Runtime nor a model file: they check the options
translation and the decoders against hand-built float arrays. End-to-end checks
need a runtime and a model, so they live in `packages/integration`, gated on
`NITRO_ONNX_TEST_DETECT_DIR`, with `cpp/tests/gen_detect_test_model.py`
generating the synthetic graphs.
