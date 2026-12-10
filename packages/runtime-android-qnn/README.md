# @react-native-nitro-onnx/runtime-android-qnn

ONNX Runtime 1.28.2 prebuilt library with the QNN execution provider (arm64-v8a only).

- Providers: `cpu`, `qnn`, `xnnpack` — and **no NNAPI**: this variant cannot link NNAPI (both
  static providers define `NodeAttrHelper`), so `qnn` requests degrade to `cpu`, not to `nnapi`.
- `libonnxruntime.so` includes the CPU provider, so unsupported SoCs fall back to CPU instead of failing.
- Requires a Qualcomm SoC listed in the QAIRT `SnapdragonModel` table. Devices such as SM6475
  (`soc_id 715`) are rejected by `libQnnHtp.so` regardless of the Skel libraries present.
- The EP only runs quantized models with static shapes. A float `.onnx` cannot execute on the
  HTP backend; supply the quantized encoder/decoder/joiner or a context binary.

QAIRT 2.40.0 is the SDK these prebuilts are built against; it downloads from the
[Qualcomm Software Center](https://softwarecenter.qualcomm.com/api/download/software/sdks/Qualcomm_AI_Runtime_Community/All/2.40.0.251030/v2.40.0.251030.zip).

## What this package contains

Only the QNN-enabled `libonnxruntime.so` — the npm tarball stays around 8 MB. The QAIRT runtime
itself (`libQnnHtp*.so`, `libQnnSystem.so`, Stub, Skel) is **not** shipped in npm; it is copied out
of your own QAIRT SDK at build time by this package's `android/build.gradle` and merged into the
app by AGP.

This package owns the copy logic in `android/qnn-libs.gradle`, so no app-level wiring or manual
`jniLibs` copying is needed. It is the only module that applies the script: `speech` no longer
packages QAIRT files, it just prepends `ADSP_LIBRARY_PATH` to the directory this package extracts
into. The single owner of `lib/arm64-v8a/libonnxruntime.so` is decided in the build graph, not on
disk — see [Installing alongside the CPU package](#installing-alongside-the-cpu-package) below.
Three Gradle knobs control the copy:

| Property | Meaning |
| --- | --- |
| `QNN_ROOT` | QAIRT SDK root. Unset → nothing is copied, only the prebuilt `libonnxruntime.so` ships, and `provider: "qnn"` falls back to `cpu`. |
| `QNN_HTP_VERSIONS` | Comma-separated HTP versions to package, e.g. `73` or `73,79`. Empty (default) packages every Stub/Skel found in the SDK. |
| `QNN_MIN_API_MINOR` | QNN API minor the prebuilts were built against (default `30`). An SDK with a lower value fails the build — onnxruntime rejects the interface and sherpa-onnx reads past the end of the vtable. |

```sh
QNN_ROOT=/path/to/qairt QNN_HTP_VERSIONS=79 ./gradlew assembleRelease
```

Files are split by role:

- `libQnnHtp.so`, `libQnnHtpPrepare.so`, `libQnnSystem.so`, `libQnnCpu.so`, `libQnnHtpV<n>Stub.so`
  → `jniLibs` → `lib/arm64-v8a/` (ARM ELF, loaded by the dynamic loader).
- `libQnnHtpV<n>Skel.so` → `assets/qnn/` → extracted to `filesDir` at runtime, where
  `ADSP_LIBRARY_PATH` points for the first QNN `dlopen` (Hexagon DSP ELF; the ARM linker cannot
  load it and fastrpc only reads real files).

`validateQnnSdk` runs first (bound to `preBuild` as well) and fails the build on an API-version
mismatch or on a pinned HTP version that is missing its Stub/Skel pair — a copy task with no
sources would otherwise be skipped as `NO-SOURCE` and ship an APK without them. The copies print
their volume (`[nitro-onnx] QNN jniLibs: N files, X MB -> lib/arm64-v8a`).

## How the runtime reaches the app

Two things happen outside the plain copy step, and both are easy to miss when wiring QNN
into an app by hand.

**The Skel is an asset, not a native library.** `libQnnHtpV<n>Skel.so` is a Hexagon DSP ELF
(`e_machine QUALCOMM DSP6`) — nothing on the ARM side can `dlopen` it, and fastrpc only
accepts a **real filesystem path**, never a zip entry inside the APK. Since AGP 3.6+ packs
native libraries uncompressed and maps them straight out of the APK (`extractNativeLibs=false`
by default), a Skel placed in `jniLibs` would have no path to hand to the DSP and would sit in
the APK unused. It ships to `assets/qnn/` instead and is extracted at runtime:

1. `QnnSkelInstaller` (a `ContentProvider` declared by this module) copies `assets/qnn/*Skel.so`
   into `<filesDir>/qnn` before any application code runs. This is the only extractor:
   `OnnxSpeechPackage.ensureResources()` just prepends that directory to `ADSP_LIBRARY_PATH`
   through `setQnnSkelDir()`, and speech no longer packages QAIRT files itself.
2. Core's QNN discovery then prefers that copy over the vendor image and overrides
   `ADSP_LIBRARY_PATH` with it, because a bundled `libQnnHtp.so` only pairs with a Skel from the
   same QAIRT build. The vendor image usually carries an older Skel (2.24 on a Snapdragon 8
   Elite), which fails `backendCreate` with `QNN_COMMON_ERROR_INCOMPATIBLE_BINARIES`. When no
   app copy exists, the vendor directory and its own Skel are used as before.
3. Only afterwards is a session or recogniser created, so `libQnnHtp.so` is `dlopen`ed with the
   DSP search path already in place. `ADSP_LIBRARY_PATH` is read when the backend loads its Skel
   and only takes effect once per process, which is why extraction happens at startup instead of
   lazily. `NITRO_ONNX_QNN_SKEL_DIR` overrides the directory for experiments.

**The vendor fastrpc library has to be declared.** `libQnnHtp.so` only lists
`libc/libm/libdl/liblog` as `DT_NEEDED` — it `dlopen`s the vendor library `libcdsprpc.so` at
runtime. Android 11+ hides vendor libraries from apps unless they are declared, and without
that entry `qnn_interface.deviceCreate()` fails with error **14001** even though every QNN
user-space library is packaged. The manifest therefore carries:

```xml
<uses-native-library android:name="libcdsprpc.so" android:required="false" />
```

`required="false"` is what keeps this harmless: on devices that do not ship the library
(MediaTek platforms, for example) the app still installs and runs, the QNN path is simply
never taken — no manifest error, no install filter, no crash. It is declared unconditionally
rather than only when `QNN_ROOT` is set because an Android library manifest has no
conditional-entry mechanism (the only alternatives are generated manifests or per-flavour
manifest dirs, both of which force the consuming app to match flavours), and the declaration
costs nothing when unused. If your app already declares it, the merged manifest carries two
identical entries — AGP accepts that and the duplicate has no runtime effect.

## FastRPC distribution boundary

This package does **not** vendor Qualcomm's FastRPC libraries. It ships the
QAIRT user-space libraries and Skels. Its own
`android/src/main/AndroidManifest.xml` carries the canonical
`<uses-native-library android:name="libcdsprpc.so" android:required="false" />`
declaration, so a standalone QNN runtime install does not depend on Speech's
manifest. Speech keeps a compatibility copy because it applies
`qnn-libs.gradle` instead of depending on this binary-only Gradle module. That
keeps the package portable across devices that expose the vendor library and
devices that do not.

A test or benchmark APK may bundle `libcdsprpc.so` plus its transitive
dependencies when the app linker namespace hides them. That is a device-specific
workaround and must be treated as an opt-in in the QNN runtime package, not an
unconditional dependency of the Vision package. Before enabling it for release:

- record the source, version and redistribution license of every bundled
  `lib*dsprpc.so`, `libxdsprpc.so` and transitive vendor library;
- verify the ABI and `DT_NEEDED` closure on each target Android version and OEM
  partition layout;
- ship only libraries classified as app-private; leave system-provided FastRPC
  libraries to the vendor partition;
- load exactly one FastRPC implementation. Never call
  `System.loadLibrary("adsprpc")` in addition to a bundled `libcdsprpc.so`,
  otherwise QNN aborts with two `libxdsprpc` instances.

## QNN API version floor

The prebuilts are compiled against **QNN API 2.30.0**, which is what QAIRT **2.40.0** exposes:

```
qairt/sdk.yaml                  version: 2.40.0     build_id: 251030114326_189385
qairt/include/QNN/QnnCommon.h   QNN_API_VERSION_MAJOR/MINOR/PATCH = 2 / 30 / 0
```

The SDK version (`2.40.0`) and the interface API version (`2.30.0`) are different numbering
schemes, and `sdk.yaml`'s `qnn_backend_api_version` is a third one — only `QnnCommon.h`
decides compatibility.

An SDK whose `QNN_API_VERSION_MINOR` is below **30** is not supported:

- onnxruntime negotiates the version (`GetQnnInterfaceProvider` in `qnn_backend_manager.cc`):
  major must match, minor/patch must be at least the compiled-in ones, otherwise it fails with
  `Unable to find a valid interface for ...`.
- sherpa-onnx (`csrc/qnn/qnn-backend.cc`) takes the first provider's interface function table
  **without any version check**. An older SDK means a shorter table, so calls run past its end —
  a crash or a call into an unrelated function, not a clean error. This is the path used by the
  streaming QNN ZIP-Former transducer, which talks to `libQnnHtp.so` directly instead of going
  through ONNX Runtime.

`validateQnnSdk` reads `$QNN_ROOT/include/QNN/QnnCommon.h` and fails the build instead of
shipping that. Override the floor with `-PQNN_MIN_API_MINOR=<n>` only if you rebuilt the
prebuilts against a different SDK. A newer SDK (minor >= 30) is accepted by both sides, since
the interface table only grows, but it is still worth a device smoke test.

To find the HTP version a device needs, run once with no `QNN_HTP_VERSIONS` and check logcat
for the loaded `libQnnHtpV<ver>Skel.so`.

## QNN SDK size: what actually lands in your APK

QAIRT libraries are large and they are copied per build, not per package — the cost is paid once
in the APK, but it is easy to add 20 MB or 150 MB without noticing. Measured with QAIRT 2.40.0
(API 2.30) for `aarch64-android`:

| File | Size | Needed for |
| --- | --- | --- |
| `libQnnHtpPrepare.so` | 74.2 MB | model-library (non-context-binary) models only |
| `libQnnCpu.so` | 6.4 MB | unsupported-op fallback inside the QNN EP |
| `libQnnSystem.so` | 2.6 MB | context binary / model introspection |
| `libQnnHtp.so` | 2.5 MB | HTP backend |
| `libQnnHtpV73Stub.so` | 0.6 MB | one HTP version (V68/V69 slightly smaller, V81 0.63 MB) |
| `libQnnHtpV73Skel.so` | 9.8 MB | the matching DSP binary (V68 8.7 MB … V81 10.6 MB) |

Resulting footprint, `arm64-v8a` only:

| Setup | Added to the APK |
| --- | --- |
| Core four + one HTP version (`QNN_HTP_VERSIONS=79`) | ≈ 96 MB |
| Core four + all six HTP versions (default) | ≈ 147 MB |
| Core three + one HTP version (no `libQnnHtpPrepare.so`) | ≈ 22 MB |

Measured on a real debug build: pinning `79` took the APK from 252 MB to 343 MB (the
`libQnnHtpPrepare.so` payload dominates). `jniLibs` are stored uncompressed, and the copied
`assets/qnn` Skel also lands in the APK as-is, so the copy volume is essentially the growth.

So: **always pin `QNN_HTP_VERSIONS` to the version of your target device** (73 covers V68-era
8-series, 75/79/81 newer parts), and drop `libQnnHtpPrepare.so` if you only ship context binaries —
it is three quarters of the total on its own. `libQnnCpu.so` is optional too, but without it
unsupported operators have no CPU fallback inside the QNN EP.

Those are build-output sizes; the npm packages do not grow. The same volume sits inside any
prebuilt APK/AAB you distribute.

### Redistribution

Copying the runtime out of your SDK at build time keeps redistribution on your side of the
license: the QAIRT license allows shipping the runtime as part of an application for Qualcomm
devices, forbids shipping it as a standalone SDK, and requires the notices to travel with it. That
is why this package stays "bring your own SDK" and why the tarball's `NOTICE` /
`THIRD_PARTY_LICENSES` describe the QAIRT terms. If you publish the libraries in your own artifact
repository, keep the Qualcomm notices alongside them and do not strip the `.so` files.

## QAIRT runtime libraries are never bundled in npm

Bundling the SDK contents inside a published npm package is outside what the QAIRT license
supports, so this package ships only `libonnxruntime.so` and copies the SDK libraries at build
time. Two consequences:

- The build fails fast on a bad `QNN_ROOT`, a missing Stub/Skel pair, or an SDK older than the
  QNN API the prebuilts need.
- A device without QNN libraries still works: this `libonnxruntime.so` registers `QNN`,
  `XNNPACK` and `CPU` (verified with `OrtApi::GetAvailableProviders`) and carries no NNAPI EP,
  which cannot coexist with QNN (both static providers define `NodeAttrHelper`). The JS-side
  provider resolution therefore downgrades `qnn` straight to `cpu` — never to `nnapi` — when the
  host libraries are missing or the vendor image is not version-compatible.

`libQnnHtpPrepare.so` is required for model-library (non-context-binary) models; missing it
produces the misleading `HTP Prepare backend loading failed` message at graph initialization.
An API-version mismatch between `libQnnHtp.so` and the ORT build surfaces as an `InitLog`
11002-style failure instead.

## NPU acceleration can be slower than CPU — measure first

Shipping this `libonnxruntime.so` makes `provider: "qnn"` *possible*; it does not make it
faster. Do not assume HTP beats the CPU provider — on a streaming workload it often does not.

In a streaming transducer the joiner runs once per frame: a 480 ms chunk with 10 ms frames is
~1800 calls for 18 s of audio, and every call pays a fixed FastRPC dispatch cost (typically
4–7 ms per invocation on HTP). That fixed cost easily exceeds the arithmetic it saves, so a
whole-model `provider: "qnn"` setup can end up slower than plain `cpu`.

A large encoder is not automatically a win either: at batch=1 there is no batching to amortise
launch overhead, so the DSP stays underutilised. On a 325 MB encoder measured for this
package, HTP took ~50 ms per call against ~30 ms on CPU.

Start-up is a separate cost. The model-library form (`encoder.so` / `decoder.so` /
`joiner.so`) makes the HTP runtime finalise the graphs on first load — measured on an SM8750,
`loaded in 36.8 s` for the `.so` form against `488 ms` for the same model as pre-compiled
context binaries (`*.bin`). The `.bin` form also decoded faster (138 ms vs 365 ms for 10 s
of audio) and produced the same transcript.

Before shipping a QNN backend, take a CPU baseline:

1. Pass `provider: "cpu"` explicitly (it is also the default, but be explicit so the result is
   unambiguous).
2. Same audio, same models, same decoding options; record wall-clock time **and** the
   transcript — quantized QNN context binaries are often faster but less accurate, and both
   effects ship together.
3. Break the time down per component (encoder / decoder / joiner call count and per-call
   latency). If `joiner calls × 4–7 ms` dominates the total, whole-model offload is the wrong
   choice; consider encoder-only offload, and only if the encoder's NPU per-call latency really
   beats CPU.
4. Warm up before timing: the first `provider: "qnn"` creation loads `libQnnHtpPrepare.so` and
   prepares the HTP graphs (and, with model libraries, finalises them), which adds noticeable
   start-up time that must not be averaged into steady-state latency.
5. Keep the verdict in the app — make the provider an explicit constant with the measured
   numbers and the date in a comment, so nobody re-runs the same experiment later.

## Installing alongside the CPU package

This package only covers `arm64-v8a`. Install it **together with**
`@react-native-nitro-onnx/runtime-android`, which supplies `armeabi-v7a` / `x86` / `x86_64`.

Both would otherwise contribute `lib/arm64-v8a/libonnxruntime.so`, and Gradle refuses an APK with
two files at the same lib path. One rule decides it for all three modules — `runtime-android`,
`runtime-android-qnn` and `speech` each apply `android/qnn-variant.gradle` read-only and read the
same `ext.nitroOnnxQnnVariant`:

| Input | Effect |
| --- | --- |
| `QNN_ROOT` set, plain not forced | arm64-v8a is the QNN build |
| `:react-native-nitro-onnx_speech` in the build | speech links and packages the prebuilt (`owner = "speech"`) |
| otherwise | this package ships it (`owner = "runtime-android-qnn"`) |
| no QNN build | `runtime-android` keeps the plain `arm64-v8a` copy |

The rule never trusts a sibling directory: it reads the autolinked projects and the prebuilt
packages themselves. It fails the build instead of shipping an incomplete APK when `QNN_ROOT` is
set but `runtime-android-qnn` was never autolinked, when its prebuilt `libonnxruntime.so` is
missing, or when `speech` is in the build while `speech-android-qnn`'s QNN sherpa prebuilts are
missing — that last combination used to send speech down the plain CMake path while the QNN
runtime was packaged, leaving the APK with no consistent arm64 runtime.
Exactly one module contributes per build, and no app-level exclusion is needed.
`speech-android` / `speech-android-qnn` follow the identical rule for their own sherpa `.so` files.

There is no NNAPI in this variant: the QNN and NNAPI providers both compile
`providers/shared/utils/utils.cc`, and the linker rejects the duplicate
`onnxruntime::NodeAttrHelper` symbol. NNAPI lives in the CPU package's `arm64-v8a` build.
