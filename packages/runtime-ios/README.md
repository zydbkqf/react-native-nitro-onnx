# @react-native-nitro-onnx/runtime-ios

ONNX Runtime 1.28.2 static xcframework (CPU + CoreML) used by `react-native-nitro-onnx`.

- Target: iOS 15.0+, arm64 device and arm64/x86_64 simulator
- Providers: `cpu`, `coreml`
- No JavaScript code, no autolinking entry. Ships both a podspec and a `Package.swift`.

CocoaPods:

```ruby
pod 'RNNitroOnnxRuntimeIos', :path => '../node_modules/@react-native-nitro-onnx/runtime-ios'
```

Swift Package Manager (local path dependency; `Package.swift` exposes one product,
`NitroOnnxRuntimeIos`, backed by the `onnxruntime` binary target):

```swift
dependencies: [
    .package(path: "../node_modules/@react-native-nitro-onnx/runtime-ios")
]
```

A local `path:` binary target only works for path dependencies. Publishing this as a
registry-hosted SPM package means moving the binary target to a `.zip` URL with a
`checksum:`, which is a separate release job.

The binary is identical to `build/sherpa-onnx/build-ios/ios-onnxruntime/1.28.2/onnxruntime.xcframework`;
see `manifest.json` for the exact build inputs.
