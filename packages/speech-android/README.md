# @react-native-nitro-onnx/speech-android

sherpa-onnx 2.0.3 prebuilt libraries for `react-native-nitro-onnx`.

- ABIs: `arm64-v8a`, `armeabi-v7a`, `x86`, `x86_64`
- Ships `libsherpa-onnx-c-api.so` and `libsherpa-onnx-cxx-api.so` only. ONNX Runtime comes from
  `@react-native-nitro-onnx/runtime-android`.
- Install both packages; the `.so` names do not overlap, so no ABI folder juggling is needed.

With the QNN runtime installed, swap `arm64-v8a` to `@react-native-nitro-onnx/speech-android-qnn`,
same as the runtime packages do.
