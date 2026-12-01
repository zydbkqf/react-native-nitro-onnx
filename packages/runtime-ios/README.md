# @react-native-nitro-onnx/runtime-ios

ONNX Runtime 1.28.2 static xcframework (CPU + CoreML) used by `react-native-nitro-onnx`.

- Target: iOS 15.0+, arm64 device and arm64/x86_64 simulator
- Providers: `cpu`, `coreml`
- No JavaScript code, no autolinking entry. Consumed as a CocoaPods dependency.

```ruby
pod 'RNNitroOnnxRuntimeIos', :path => '../node_modules/@react-native-nitro-onnx/runtime-ios'
```

The binary is identical to `build/sherpa-onnx/build-ios/ios-onnxruntime/1.28.2/onnxruntime.xcframework`;
see `manifest.json` for the exact build inputs.
