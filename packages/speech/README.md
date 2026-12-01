# @react-native-nitro-onnx/speech

sherpa-onnx 2.0.3 static xcframework, iOS side, used by `react-native-nitro-onnx`.

- Target: iOS 15.0+, arm64 device and arm64/x86_64 simulator
- Contents: `SherpaOnnxC.xcframework` only (the 13 sherpa static libs merged per slice)
- No ONNX Runtime. Pair it with `@react-native-nitro-onnx/runtime-ios`, which supplies ORT.

The TypeScript API and C++ glue (`cpp/`, `nitrogen/`) still live in the root
`react-native-nitro-onnx` package; this package moves code in a later step, once every
binary is split out.

```ruby
pod 'RNNitroOnnxSpeechIos', :path => '../node_modules/@react-native-nitro-onnx/speech'
```

Frameworks must also come from the runtime package:

```ruby
pod 'RNNitroOnnxRuntimeIos', :path => '../node_modules/@react-native-nitro-onnx/runtime-ios'
```
