# react-native-nitro-onnx

Nitro bindings for on-device ONNX inference in React Native. This package is a thin facade:
`src/index.ts` is a single `export * from "@react-native-nitro-onnx/speech"`, so
`import { ... } from "react-native-nitro-onnx"` keeps resolving as more domains land.

Install the facade and let its dependencies pull everything else:

```sh
yarn add react-native-nitro-onnx
```

That covers CPU inference on both platforms: `react-native-nitro-onnx` depends on
`@react-native-nitro-onnx/speech`, which depends on `@react-native-nitro-onnx/speech-android`
(which in turn brings `@react-native-nitro-onnx/runtime-android`) and
`@react-native-nitro-onnx/runtime-ios`. Nothing else has to be named by hand.

For the Qualcomm Hexagon NPU build, add the two QNN packages on top — they are additive, not a
replacement, and arm64-v8a picks them automatically when the app is built with `QNN_ROOT`:

```sh
yarn add @react-native-nitro-onnx/speech-android-qnn
```

Pin the HTP version you target (`QNN_HTP_VERSIONS` in `android/gradle.properties`); see
`@react-native-nitro-onnx/runtime-android-qnn` for the SDK requirements and the packaging it
performs. The QAIRT runtime (`libQnnHtp.so` and friends) is never bundled — Qualcomm's license
does not grant redistribution.

Engine coverage lives in `@react-native-nitro-onnx/speech`: ASR, TTS, VAD, keyword spotting,
speaker identification and diarization, punctuation, speech enhancement, audio tagging,
source separation and forced alignment. Its README documents the models and per-engine examples.
