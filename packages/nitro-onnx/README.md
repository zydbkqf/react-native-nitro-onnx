# react-native-nitro-onnx

Nitro bindings for on-device ONNX inference in React Native. This package is a thin facade:
it re-exports the domain packages so `import { ... } from "react-native-nitro-onnx"` keeps
working as more domains land.

| Package | Contents |
| --- | --- |
| `@react-native-nitro-onnx/core` | ONNX Runtime `Session`, `OrtValue`, tensor and provider primitives |
| `@react-native-nitro-onnx/speech` | sherpa-onnx engines: ASR, TTS, VAD, keyword spotting, speaker, diarization, punctuation, enhancement, tagging, separation, alignment |
| `@react-native-nitro-onnx/runtime-ios` / `runtime-android` / `runtime-android-qnn` | ONNX Runtime binaries |

Binary packages are separate on purpose: ONNX Runtime and sherpa-onnx are ~200 MB on iOS and
~100 MB on Android, and npm rejects a version above 256 MB unpacked. Install what your app uses:

```sh
# speech, CPU only
yarn add react-native-nitro-onnx \
  @react-native-nitro-onnx/runtime-ios \
  @react-native-nitro-onnx/runtime-android \
  @react-native-nitro-onnx/speech \
  @react-native-nitro-onnx/speech-android

# speech on Qualcomm NPU: add the two QNN packages as well, then take arm64-v8a from them
yarn add @react-native-nitro-onnx/runtime-android-qnn \
  @react-native-nitro-onnx/speech-android-qnn
```

The QAIRT runtime (`libQnnHtp.so` and friends) is never bundled — Qualcomm's license does not
grant redistribution. See `@react-native-nitro-onnx/runtime-android-qnn` for where to put it.
