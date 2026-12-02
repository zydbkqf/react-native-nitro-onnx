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

## Consuming from a host module

Every package declares its own namespace, so no two AARs can ever generate the same `R`
or `BuildConfig` class: `com.margelo.nitro.onnx.runtime.android` here,
`com.margelo.nitro.onnx.runtime.android.qnn` for the QNN runtime,
`com.margelo.nitro.onnx.speech.android` and `...speech.android.qnn` for the sherpa
binaries, and `com.margelo.nitro.onnx.speech` for the module that carries the code.

Including the package as a Gradle module is enough — `include ":nitro-runtime"` plus a
`projectDir` pointing at `.../runtime-android/android` builds a normal AAR in a host build
(no `AndroidManifest.xml` is needed: AGP only requires one for an application module).

Two things to avoid in that setup:

- **Do not re-declare the `.so` files in the app's `sourceSets.main.jniLibs`.** The AAR already
  carries them; adding the same folder on top makes `mergeDebugJniLibFolders` fail with
  `Duplicate resources`.
- **Do not apply `runtime-android-qnn/android/qnn-libs.gradle` in the app module as well.** The
  root package's `speech` module already applies it, and the two copy tasks would each drop a
  set of QAIRT libraries into `jniLibs`, which AGP rejects. Apply it exactly once, in the
  module that owns it, or rely on `QNN_ROOT` being visible to the root package.
