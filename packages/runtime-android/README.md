# @react-native-nitro-onnx/runtime-android

ONNX Runtime 1.28.2 prebuilt libraries (CPU + NNAPI) for `react-native-nitro-onnx`.

- ABIs: `arm64-v8a`, `armeabi-v7a`, `x86`, `x86_64`
- Providers: `cpu`, `nnapi`
- Ships `libonnxruntime.so` only. `libsherpa-onnx-*.so` live in the audio packages.

The Gradle module in `android/build.gradle` exposes the prebuilt libraries through
`sourceSets.main.jniLibs`, so a host module can import the `.so` files without rebuilding them.

Do not install this alongside `@react-native-nitro-onnx/runtime-android-qnn` for the arm64-v8a
target: both provide `libonnxruntime.so` for the same ABI. With the QNN package present, exclude
the `arm64-v8a` folder from this package.
