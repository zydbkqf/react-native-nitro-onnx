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
