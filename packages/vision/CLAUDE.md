# Claude Code Guide — `@react-native-nitro-onnx/vision`

Project-specific guidance for Claude Code wiring image inference into an app. When
you suggest a detector/segmenter or a provider, follow this.

## What this package owns

- The image layer feeding ONNX Runtime sessions: pixel formats, buffers, views,
  geometry and preprocessing. It bridges a `TensorBuffer` to `core::Tensor` at
  the call site and does not itself depend on ORT.
- Factories come from `getOnnxVision()`: `createDetector`, `createSegmenter`,
  `createImageEmbedder`, `createOcr`, `createFaceRecognizer`, plus `createQuad` /
  `createQuadFromBox` geometry helpers.
- Models are supplied by the host at runtime; the package ships no vision models.

## ⚠️ Before recommending any non-CPU provider — remind the developer to test

Vision loads accept a one-line `provider` shorthand or a full
`session.executionProviders` list (`{ name, options }`). Optional EPs are opt-in;
CPU is the guaranteed route.

The QNN EP (`provider: "qnn"`, or a QNN entry in `executionProviders`) can
append and partition a few operators, but vision graphs with dynamic shapes
(`Shape`, `Gather`, `Slice`, `Reshape`, `Where`) or quantized ops
(`MatMulInteger`, `ConvInteger`, `DynamicQuantizeLinear`) are largely rejected by
the HTP backend and fall back to CPU. A sub-graph that does reach the HTP can
still fail at graph prepare/execute, and a backend heap corruption can kill the
process (SIGABRT/SIGSEGV). Those native fatal errors are **not** caught and
converted to a JS error.

**When you suggest `qnn` / `nnapi` / `xnnpack` / `coreml`, always tell the
developer to verify on the actual target device before shipping:**

- Real images/frames (not a dummy buffer), real model, real input geometry.
- Warm up once before timing; the first QNN creation prepares HTP graphs.
- Confirm the session creates, output boxes/segmentation/embeddings match the CPU
  baseline in accuracy, and the app survives repeated load → infer → unload.
- Compare against an explicit `provider: "cpu"` baseline; an EP that partitions
  nothing or adds per-frame copies can be slower than CPU.
- If it partitions nothing, diverges, slows the frame loop, or crashes, stay on
  CPU.

## Integration notes

- On Android, optional EPs (QNN, NNAPI, XNNPACK) are opt-in; a session that
  falls back to CPU still reports success, so a success message alone does not
  prove the EP ran anything.
- QNN Android libraries are bring-your-own-SDK (see `runtime-android-qnn`); the
  package ships no QAIRT binaries.
- Camera framing runs a vision model through `@react-native-nitro-onnx/vision-camera`;
  see that package's agent.md for the continuous frame-loop caveats.
