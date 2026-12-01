# @react-native-nitro-onnx/speech

The speech engines of `react-native-nitro-onnx`, built on sherpa-onnx 2.0.3: this package
owns the code (TypeScript specs, C++ glue, Kotlin and Swift wiring) and the iOS sherpa
binary.

- **ASR** offline / streaming, TTS, VAD, keyword spotting, speaker search and verify,
  diarization, punctuation, speech enhancement, audio tagging, source separation,
  forced alignment and language identification
- iOS 15.0+, arm64 device and arm64/x86_64 simulator; Android minSdk 24, 4 ABIs

## What comes along

`speech` declares exact-version dependencies so one install covers both platforms:

| Dependency | Why |
| --- | --- |
| `@react-native-nitro-onnx/speech-android` | sherpa `.so` for Android (brings `runtime-android`) |
| `@react-native-nitro-onnx/runtime-ios` | ONNX Runtime for iOS (`RNNitroOnnxRuntimeIos` pod) |

Add `@react-native-nitro-onnx/speech-android-qnn` to get the QNN build on arm64-v8a; the
plain packages then drop their own arm64 `jniLibs` so Gradle does not see duplicate paths.

## CocoaPods

```ruby
pod 'RNNitroOnnxSpeechIos', :path => '../node_modules/@react-native-nitro-onnx/speech'
pod 'RNNitroOnnxRuntimeIos', :path => '../node_modules/@react-native-nitro-onnx/runtime-ios'
```

The sherpa headers needed to compile the C++ glue ship inside this package
(`thirdparty/sherpa-onnx/include`); the macOS static libraries used by the host C++ tests
are gitignored and rebuilt locally.
