# @react-native-nitro-onnx/speech-android-qnn

sherpa-onnx 2.0.3 prebuilt libraries built against the QNN SDK, `arm64-v8a` only.

- Ships `libsherpa-onnx-c-api.so` and `libsherpa-onnx-cxx-api.so` only, linked with
  `SHERPA_ONNX_ENABLE_QNN`.
- Install together with `@react-native-nitro-onnx/runtime-android-qnn`.
- No NNAPI: NNAPI users take `@react-native-nitro-onnx/speech-android` instead, together with
  `@react-native-nitro-onnx/runtime-android`.

The QAIRT runtime (`libQnnHtp.so` and friends) is **not** bundled here either — same Qualcomm
license constraint as the runtime package. See `@react-native-nitro-onnx/runtime-android-qnn`
for the file list and destinations.

## QNN on Android: how the two packages combine

This package is the sherpa half of QNN support: `libsherpa-onnx-c-api.so` and
`libsherpa-onnx-cxx-api.so` compiled with `SHERPA_ONNX_ENABLE_QNN`. That enables
sherpa-onnx's own QNN backend (`csrc/qnn/*`), which talks to `libQnnHtp.so` directly
instead of going through an ONNX Runtime EP. The other half — the QNN-enabled
`libonnxruntime.so` and the QAIRT runtime libraries copied out of your SDK — is
`@react-native-nitro-onnx/runtime-android-qnn`.

QNN is opt-in and arm64-v8a only. Nothing here is used unless the app is built with
`QNN_ROOT`:

```properties
# android/gradle.properties (or an environment variable of the same name)
QNN_ROOT=/path/to/qairt        # QAIRT SDK root
QNN_HTP_VERSIONS=79            # optional: comma-separated HTP versions, e.g. 73,75
```

The packages are additive, not alternatives, so install both halves next to the plain
ones:

| Build | arm64-v8a sherpa | arm64-v8a ONNX Runtime |
| --- | --- | --- |
| `QNN_ROOT` set | `speech-android-qnn` | `runtime-android-qnn` |
| unset, or `-PnitroOnnxForcePlainArm64=true` | `speech-android` (CPU + NNAPI) | `runtime-android` (CPU + NNAPI) |

Both packages apply the same rule in `android/build.gradle`, so exactly one arm64-v8a
copy of each library reaches the APK and there is nothing to exclude by hand.
`provider: "qnn"` still has to be passed per model — the default provider stays `cpu`.
See [`@react-native-nitro-onnx/speech`](../speech/README.md) for `AsrModelConfig`
(`qnnBackendLib`, `qnnSystemLib`) and the context-binary mapping.

QNN HTP models must be quantized with static shapes; the regular float `.onnx` files
cannot run on the HTP backend. Which files go to `jniLibs` and which to `assets/qnn`, the
runtime Skel extraction, the `libcdsprpc.so` manifest entry, APK growth and the copy-task
knobs are all documented in
[`@react-native-nitro-onnx/runtime-android-qnn`](../runtime-android-qnn/README.md).

## QNN SDK version compatibility

Both QNN prebuilts — the QNN build of `libsherpa-onnx-c-api.so` here, and the QNN EP
`libonnxruntime.so` in the runtime package — are compiled against **QNN API 2.30.0**,
which QAIRT 2.40.0 exposes. An SDK with a lower `QNN_API_VERSION_MINOR` is not only
unsupported, it is unsafe: sherpa-onnx (`csrc/qnn/qnn-backend.cc`) takes the first
provider's interface function table **without any version check**, so a shorter table
means calls run past its end — a crash or a call into an unrelated function rather than a
clean error. This is exactly the path the streaming QNN ZIP-Former transducer takes.

A newer SDK (minor >= 30) is accepted by both sides, because the interface table only
grows, but it is still worth a device smoke test. The Gradle gate (`validateQnnSdk` /
`QNN_MIN_API_MINOR`) that refuses to build against an older SDK lives in
[`@react-native-nitro-onnx/runtime-android-qnn`](../runtime-android-qnn/README.md).

Everything from the QNN runtime must come from **one** SDK: `libQnnHtp.so`,
`libQnnHtpPrepare.so`, `libQnnSystem.so`, `libQnnCpu.so`, the `libQnnHtpV<ver>Stub.so` and
its matching `Skel.so`, plus the interface headers the prebuilts were compiled against.
Context binaries are stricter still — they are bound to both the generating SDK and the
HTP architecture.
