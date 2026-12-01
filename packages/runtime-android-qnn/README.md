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
