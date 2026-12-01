# @react-native-nitro-onnx/runtime-android-qnn

ONNX Runtime 1.28.2 prebuilt library with the QNN execution provider (arm64-v8a only).

- Providers: `cpu`, `qnn`
- `libonnxruntime.so` includes the CPU provider, so unsupported SoCs fall back to CPU instead of failing.
- Requires a Qualcomm SoC listed in the QAIRT `SnapdragonModel` table. Devices such as SM6475
  (`soc_id 715`) are rejected by `libQnnHtp.so` regardless of the Skel libraries present.

## QAIRT runtime libraries

The QAIRT runtime (`libQnnHtp.so`, `libQnnHtpPrepare.so`, `libQnnSystem.so`, plus the Hexagon
Skel/Stub) is **not bundled** in this package: QAIRT binaries are distributed under Qualcomm's
license, which does not grant redistribution rights. Provide the SDK path at build time:

```sh
QNN_ROOT=/path/to/qairt ./gradlew assembleRelease
```

`libQnnHtpPrepare.so` is required for model-library (non-context-binary) models; missing it produces
a misleading `HTP Prepare backend loading failed` message at graph initialization.

## Installing alongside the CPU package

This package only covers `arm64-v8a`. Install it **together with**
`@react-native-nitro-onnx/runtime-android`, which supplies `armeabi-v7a` / `x86` / `x86_64`,
and take `arm64-v8a` from this package so the two `libonnxruntime.so` files do not collide.
See the "Using this together with the QNN package" section in the CPU package README.
