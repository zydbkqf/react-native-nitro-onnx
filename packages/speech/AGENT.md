# Agent Guide — `@react-native-nitro-onnx/speech`

Guidance for AI agents (coding assistants, install/deploy assistants) working in
this package. Keep this in mind when wiring speech engines into an app.

## What this package owns

- TypeScript specs, C++ glue, Kotlin/Swift wiring, and the iOS sherpa binary.
- Android inference binaries live in sibling packages: `speech-android` (CPU +
  NNAPI) and `speech-android-qnn` (CPU + QNN for the Hexagon NPU). Install both;
  the build picks the arm64-v8a variant that matches `QNN_ROOT`.
- Engine factories come from `getOnnxSpeech()`: `createStreamingAsr`,
  `createOfflineAsr`, `createVad`, `createTts`, `createKeywordSpotter`,
  `createSpeakerManager`, `createSpeechEnhancement`, `createLanguageId`,
  `createPunctuation`, `createSourceSeparation`, `createSpeakerDiarization`,
  `createStreamingDiarization`, `createAudioTagging`, `createForcedAligner`.
- Model inputs are supplied by the host at runtime as `ModelPath` (directory +
  per-component file names); the package does not bundle speech models.

## ⚠️ Before recommending any non-CPU provider — remind the developer to test

This package supports passing `provider: "qnn"` to a QNN path, but two different
routes exist and they are not equally safe:

1. **Native `.bin` / `.so` context binary** — routed to sherpa's own QNN backend.
   These are Qualcomm-compiled with static shapes and are the supported HTP path,
   for both online and offline ASR where a dedicated QNN recognizer exists.
2. **`.onnx` through the ORT QNN Execution Provider** — the EP append is wired
   only on the **online (streaming) transducer/CTC** path. **Offline ASR does
   not route a `.onnx` to the QNN EP:** an offline `.onnx` with `provider:
   "qnn"` is rejected at recognizer creation and retried on CPU; for offline QNN
   use a native `.bin` / `.so` context binary. Even online, the EP appends and
   may partition a few operators, but real speech graphs are full of shape
   operators (`Shape`, `Gather`, `Slice`, `Reshape`, `Where`, `Concat`,
   `Unsqueeze`) and quantized ops (`MatMulInteger`, `ConvInteger`,
   `DynamicQuantizeLinear`, `DynamicQuantizeLSTM`) the HTP backend rejects.
   Rejected nodes fall back to ORT CPU; a sub-graph that reaches the HTP can
   still fail at prepare/execute (`1007`/`1011`, FastRPC/backend SSR), and a
   backend heap corruption can kill the process (SIGABRT/SIGSEGV). Those native
   fatal errors are **not** caught and converted to a JS error.

**When you suggest `provider: "qnn"` (or `nnapi` / `coreml` / `xnnpack`),
always tell the developer to verify on the actual target device before shipping:**

- Real audio input (not a dummy/zero buffer), real model, real decoding options.
- Warm up once before timing; the first QNN creation loads `libQnnHtpPrepare.so`
  and prepares HTP graphs.
- Confirm the session creates, the transcript/score matches the CPU baseline, and
  the app survives repeated load → infer → unload.
- Compare against an explicit `provider: "cpu"` baseline; NPU is often slower for
  streaming joiner/encoder-heavy graphs.
- If the EP partitions nothing, diverges, slows the loop, or crashes, keep CPU or
  ship a native static-shape `.bin`/`.so` instead.

## Integration notes

- Provider values: `"cpu" | "coreml" | "qnn" | "nnapi" | "xnnpack"`. CPU is the
  guaranteed default; a non-required EP that fails to initialize degrades to CPU
  rather than failing the load (except a `required` EP that cannot append).
- QNN Android libraries are bring-your-own-SDK: `libQnnHtp*.so`, `libQnnSystem.so`,
  Stub/Skel, and FastRPC `libcdsprpc.so` come from the integrator's QAIRT SDK,
  copied at build time by `runtime-android-qnn`. The package ships no QAIRT
  binaries.
- Async engine methods reject (Promise error) on load/decode failure; a segfault
  or heap corruption still terminates the process and cannot be recovered in JS.
- Examples for every engine are in `docs/examples/`.
