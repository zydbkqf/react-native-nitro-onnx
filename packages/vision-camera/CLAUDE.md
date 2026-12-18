# Claude Code Guide — `@react-native-nitro-onnx/vision-camera`

Project-specific guidance for Claude Code wiring the camera frame pipeline into an
app. When you suggest a camera stage or EP, follow this.

## What this package owns

- Feeds camera frames into the native Vision pipeline. JavaScript holds a
  `CameraFrame` handle and never touches pixels; the pipeline assembles in JS but
  runs native via `setPipeline`.
- Entry: `getVisionCamera({ framePolicy, maxFps })`, with `parsePipelineFrame`.
- The stage model itself is a `@react-native-nitro-onnx/vision` detector/segmenter
  loaded with `createDetector()` / `createSegmenter()`; this package only binds its
  `stageHandle` into the frame loop.

## ⚠️ Before recommending any non-CPU EP on camera frames — remind the developer to test

Camera stages run the detector model configured in
[`@react-native-nitro-onnx/vision`](../vision/agent.md). If that model uses a
non-CPU EP (`qnn`, `nnapi`, `xnnpack`, `coreml`), the same caveat applies: an EP
may reject dynamic-shape / quantized operators and fall back to CPU, and a QNN
sub-graph that reaches the HTP can fail at prepare/execute and corrupt the backend
heap, killing the app (SIGABRT/SIGSEGV) — these native crashes are **not**
converted to a JS error.

Camera framing also exercises the model continuously at frame rate, so a crash,
per-frame allocation, or EP overhead shows up fast in steady state.

**Before shipping a non-CPU camera pipeline, verify on the target device:**

- Real camera frames (real resolution, real rotation/color matrix), warm up once.
- Steady-state FPS/latency over a long live session, not a single frame.
- Output accuracy versus the CPU baseline, and no crash under repeated load →
  frames → unload.
- Keep CPU if the EP partitions nothing, slows the frame loop, or crashes.

## Integration notes

- `frameRotation` and `colorMatrix` ride the frame itself; stages receive both
  without the pipeline naming them.
- The camera pipeline inherits the detector's load-time `classes`; there are no
  per-frame options.
- Requires `react-native-nitro-modules` >= 0.37.0 for the view-level `onFrame`
  callback and generated view spec.
