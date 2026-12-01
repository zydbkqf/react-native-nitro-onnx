# @react-native-nitro-onnx/runtime-android-qnn

ONNX Runtime 1.28.2 prebuilt library with the QNN execution provider (arm64-v8a only).

- Providers: `cpu`, `qnn`
- `libonnxruntime.so` includes the CPU provider, so unsupported SoCs fall back to CPU instead of failing.
- Requires a Qualcomm SoC listed in the QAIRT `SnapdragonModel` table. Devices such as SM6475
  (`soc_id 715`) are rejected by `libQnnHtp.so` regardless of the Skel libraries present.

## QAIRT runtime libraries are not bundled — and cannot be

This package ships **only** `libonnxruntime.so`. The QAIRT runtime — `libQnnHtp.so`,
`libQnnHtpPrepare.so`, `libQnnSystem.so`, and the per-HTP-version `libQnnHtpV<n>Stub.so` /
`libQnnHtpV<n>Skel.so` pair — is distributed under Qualcomm's QAIRT license, which does not
grant redistribution rights. Bundling it inside an npm package would be a license violation,
so this is a hard constraint, not a packaging oversight.

Two ways to supply it:

1. **Through `react-native-nitro-onnx` (the root package).** Its `android/build.gradle` copies
   the runtime out of your own SDK when `QNN_ROOT` is set (`copyQnnJniLibs` and
   `copyQnnSkelAssets`), pins the API version, and fails the build when the Stub/Skel pair is
   missing:

   ```sh
   QNN_ROOT=/path/to/qairt ./gradlew assembleRelease
   ```

2. **Consuming these prebuilt packages directly.** There is no copy task here, so the files
   must be placed by hand, matching the QAIRT API version the ORT build was linked against:

   - `libQnnHtp.so`, `libQnnHtpPrepare.so`, `libQnnSystem.so`, `libQnnHtpV<n>Stub.so`
     → `android/app/src/main/jniLibs/arm64-v8a/`
   - `libQnnHtpV<n>Skel.so` → `android/app/src/main/assets/`

   Skel belongs in **assets**, not jniLibs: it is a Hexagon DSP ELF that the ARM linker cannot
   load, and fastrpc only reads real files at runtime.

`libQnnHtpPrepare.so` is required for model-library (non-context-binary) models; missing it
produces the misleading `HTP Prepare backend loading failed` message at graph initialization.
An API-version mismatch between `libQnnHtp.so` and the ORT build surfaces as an `InitLog`
11002-style failure instead.

## Installing alongside the CPU package

This package only covers `arm64-v8a`. Install it **together with**
`@react-native-nitro-onnx/runtime-android`, which supplies `armeabi-v7a` / `x86` / `x86_64`,
and take `arm64-v8a` from this package so the two `libonnxruntime.so` files do not collide.
See the "Using this together with the QNN package" section in the CPU package README.

There is no NNAPI in this variant: the QNN and NNAPI providers both compile
`providers/shared/utils/utils.cc`, and the linker rejects the duplicate
`onnxruntime::NodeAttrHelper` symbol. NNAPI lives in the CPU package's `arm64-v8a` build.
