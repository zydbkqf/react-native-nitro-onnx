# @react-native-nitro-onnx/runtime-android

ONNX Runtime 1.28.2 prebuilt libraries for `react-native-nitro-onnx`.

- ABIs: `arm64-v8a`, `armeabi-v7a`, `x86`, `x86_64`
- Providers by ABI: `arm64-v8a` = `cpu` + `nnapi` + `xnnpack`; the other three = `cpu` only
- Ships `libonnxruntime.so` only. `libsherpa-onnx-*.so` live in the audio packages.

The Gradle module in `android/build.gradle` exposes the prebuilt libraries through
`sourceSets.main.jniLibs`, so a host module can import the `.so` files without rebuilding them.

## Using this together with the QNN package

Both packages are meant to be installed when QNN is wanted: `runtime-android` supplies
`armeabi-v7a` / `x86` / `x86_64`, and `runtime-android-qnn` supplies the `arm64-v8a` build
(which also contains the CPU provider, so unsupported SoCs fall back instead of failing).

The only overlap is `arm64-v8a/libonnxruntime.so`, which both packages provide. Resolve it by
pointing the host module at the ABI folders individually instead of the whole `jniLibs` tree:

```gradle
android {
  sourceSets {
    main {
      // QNN build present: take arm64-v8a from runtime-android-qnn, the rest from here
      jniLibs.srcDirs = [
        rootProject.file('node_modules/@react-native-nitro-onnx/runtime-android-qnn/android/src/main/jniLibs/arm64-v8a'),
        rootProject.file('node_modules/@react-native-nitro-onnx/runtime-android/android/src/main/jniLibs/armeabi-v7a'),
        rootProject.file('node_modules/@react-native-nitro-onnx/runtime-android/android/src/main/jniLibs/x86'),
        rootProject.file('node_modules/@react-native-nitro-onnx/runtime-android/android/src/main/jniLibs/x86_64'),
      ]
    }
  }
}
```

Without the QNN package, use `src/main/jniLibs` as a whole (all four ABIs).

Neither package bundles the QAIRT runtime (`libQnnHtp.so`, `libQnnHtpPrepare.so`,
`libQnnSystem.so`, Stub/Skel): Qualcomm's license does not grant redistribution rights. You
supply it out of your own SDK — automatically through the root package's `QNN_ROOT` copy tasks,
or by placing the files yourself when consuming these prebuilt packages directly. Details in the
`@react-native-nitro-onnx/runtime-android-qnn` README.

NNAPI and XNNPACK exist only in this package's `arm64-v8a` build. `armeabi-v7a` / `x86` /
`x86_64` are CPU-only at API 21, so asking for provider `nnapi` or `xnnpack` on those ABIs
falls back to `cpu`.

## Consuming from a host module

The `cpu` and `qnn` variants share the namespace `com.margelo.nitro.onnx`, so both AARs
generate an (empty) `com.margelo.nitro.onnx.R`. That is harmless while neither package
carries Java resources; if dexing ever complains about a duplicate class, move the qnn
package to `com.margelo.nitro.onnx.qnn`.
