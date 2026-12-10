# @react-native-nitro-onnx/runtime-android

ONNX Runtime 1.28.2 prebuilt libraries for `react-native-nitro-onnx`.

- ABIs: `arm64-v8a`, `armeabi-v7a`, `x86`, `x86_64`
- Providers by ABI: `arm64-v8a` = `cpu` + `nnapi` + `xnnpack`; the other three = `cpu` only
- Ships `libonnxruntime.so` only. `libsherpa-onnx-*.so` live in the audio packages.

The Gradle module in `android/build.gradle` exposes the prebuilt libraries through
`sourceSets.main.jniLibs`. It also contains an empty `NitroOnnxRuntimeAndroidPackage`: the
RN CLI only autolinks an Android package whose source exposes a `ReactPackage`, and the
class exists for that alone — it registers no module. Listing this package in the app's
`package.json` is therefore enough for its AAR (and `libonnxruntime.so`) to reach the APK.

## Using this together with the QNN package

Both packages are meant to be installed when QNN is wanted: `runtime-android` supplies
`armeabi-v7a` / `x86` / `x86_64`, and `runtime-android-qnn` supplies the `arm64-v8a` build
(which also contains the CPU provider, so unsupported SoCs fall back instead of failing).

The only overlap is `arm64-v8a/libonnxruntime.so`, and this module resolves it on its own:

- `QNN_ROOT` set **and** `runtime-android-qnn` installed → this AAR is built without
  `arm64-v8a/libonnxruntime.so` (a packaging exclude, logged as
  `[nitro-onnx] runtime-android: arm64-v8a comes from runtime-android-qnn`), so the APK gets
  exactly one copy
- otherwise → all four ABIs ship from here, including the NNAPI/XNNPACK-capable `arm64-v8a`
- `-PnitroOnnxForcePlainArm64=true` → plain `arm64-v8a` even when the QNN package is present

Nothing has to be wired in the app module: do not point `sourceSets.main.jniLibs` at individual
ABI folders, and do not apply `qnn-libs.gradle` a second time (see below).

Neither package bundles the QAIRT runtime (`libQnnHtp.so`, `libQnnHtpPrepare.so`,
`libQnnSystem.so`, Stub/Skel): Qualcomm's license does not grant redistribution rights. You
supply it out of your own SDK — automatically through the root package's `QNN_ROOT` copy tasks,
or by placing the files yourself when consuming these prebuilt packages directly. Details in the
`@react-native-nitro-onnx/runtime-android-qnn` README.

NNAPI and XNNPACK exist only in this package's `arm64-v8a` build. `armeabi-v7a` / `x86` /
`x86_64` are CPU-only at API 21, so asking for provider `nnapi` or `xnnpack` on those ABIs
falls back to `cpu`.

## How the prebuilts reach the APK

Every package declares its own namespace, so no two AARs can ever generate the same `R`
or `BuildConfig` class: `com.margelo.nitro.onnx.runtime.android` here,
`com.margelo.nitro.onnx.runtime.android.qnn` for the QNN runtime,
`com.margelo.nitro.onnx.speech.android` and `...speech.android.qnn` for the sherpa
binaries, and `com.margelo.nitro.onnx.speech` for the module that carries the code.

Autolinking adds this module to the app build; do not `include` it by hand as well. Pick a
project name that differs from the autolinked one (`react-native-nitro-onnx_runtime-android`)
or Gradle fails with a duplicate project name, and do not point the app's
`sourceSets.main.jniLibs` at this folder either: the AAR already carries the `.so` files and
a second copy makes `mergeDebugJniLibFolders` fail with `Duplicate resources`.

`core`, `text` and `vision` no longer copy these libraries into their own AARs. They take
the link path from this package at build time and rely on its AAR to package the `.so`, so
`@react-native-nitro-onnx/runtime-android` has to be a direct dependency of the app:
autolinking does not follow transitive dependencies. Their Gradle scripts stop with an
explicit message when the module is missing.

`runtime-android-qnn` applies its own `qnn-libs.gradle`; do not apply it a second time in the
app module, or the two copy tasks each drop a set of QAIRT libraries into `jniLibs` and AGP
rejects them. With no `QNN_ROOT` the QNN module packages no `libonnxruntime.so` at all, so
the plain `arm64-v8a` copy from this package is the one in the APK.
