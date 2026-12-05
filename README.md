# react-native-nitro-onnx

A group of React Native [Nitro Modules](https://nitro.margelo.com) packages for on-device
ONNX inference. Today the group covers the [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx)
speech engines and the ONNX Runtime builds they sit on; the same primitives are meant to
carry vision and text domains later.

One npm package would be ~200 MB unpacked on iOS and ~100 MB on Android — npm refuses anything
above 256 MB, and the accelerator builds cannot be mixed (QNN and NNAPI cannot live in the same
`libonnxruntime.so`). So the group is split: one code package per domain, one binary package per
platform and execution-provider variant. Every package pins the others to the exact same version,
because the JS, the C++ and the `.so` files have to match.

## Packages

| Package | Contents | Platforms |
| --- | --- | --- |
| [`@react-native-nitro-onnx/core`](packages/core/README.md) | C++ runtime layer — environment, session, tensor, metadata, EP selection; no JS, linked by vision/text | iOS, Android |
| [`@react-native-nitro-onnx/speech`](packages/speech/README.md) | sherpa-onnx engines — TypeScript specs, C++ glue, Kotlin/Swift wiring, iOS sherpa binary | iOS, Android |
| [`@react-native-nitro-onnx/speech-android`](packages/speech-android/README.md) | prebuilt `libsherpa-onnx-{c,cxx}-api.so`, 4 ABIs (CPU, NNAPI on arm64-v8a) | Android |
| [`@react-native-nitro-onnx/speech-android-qnn`](packages/speech-android-qnn/README.md) | the same sherpa `.so` files, arm64-v8a, QNN build | Android |
| [`@react-native-nitro-onnx/runtime-ios`](packages/runtime-ios/README.md) | ONNX Runtime 1.28.2 `onnxruntime.xcframework` (CPU + CoreML) | iOS |
| [`@react-native-nitro-onnx/runtime-android`](packages/runtime-android/README.md) | ONNX Runtime 1.28.2 `libonnxruntime.so` (CPU; NNAPI + XNNPACK on arm64-v8a) | Android |
| [`@react-native-nitro-onnx/runtime-android-qnn`](packages/runtime-android-qnn/README.md) | ONNX Runtime 1.28.2 `libonnxruntime.so` (QNN + XNNPACK, no NNAPI), plus the QAIRT copy tasks | Android |

Engine coverage in `speech`: ASR (offline and streaming, hotword biasing), TTS, VAD, keyword
spotting, voice cloning, speaker identification and diarization, spoken language identification,
speech enhancement, audio tagging, source separation, forced alignment and punctuation. Details,
model requirements and per-engine examples live in the [speech README](packages/speech/README.md)
and its [`docs/examples/`](packages/speech/docs/examples) directory.

## Installation

```bash
yarn add @react-native-nitro-onnx/speech
```

That is the whole CPU setup: `speech` pulls `@react-native-nitro-onnx/speech-android` (which brings
`runtime-android`) and `@react-native-nitro-onnx/runtime-ios`, so nothing else has to be named.

For the Qualcomm Hexagon NPU build, add the two QNN packages on top:

```bash
yarn add @react-native-nitro-onnx/speech-android-qnn
```

The QNN packages are additive, not a replacement. They only carry arm64-v8a files, and arm64-v8a
uses them whenever the app is built with `QNN_ROOT` (see
[`runtime-android-qnn`](packages/runtime-android-qnn/README.md)); without `QNN_ROOT`, arm64-v8a
keeps the plain CPU + NNAPI binaries. Each package's `android/build.gradle` applies the same
rule, so the inactive copy stays out of the APK and Gradle never reports "2 files found with
path". Pass `-PnitroOnnxForcePlainArm64=true` to select the plain arm64-v8a build explicitly.

Requirements: React Native >= 0.78, `react-native-nitro-modules` >= 0.35.8, Xcode 15 / Android
NDK 26, Android minSdk 24, iOS 15.0+. Prebuilt binaries ship inside the packages, so nothing is
downloaded or compiled at install time.

The Qualcomm QAIRT runtime (`libQnnHtp.so` and friends) is never bundled — Qualcomm's license does
not allow redistribution. Point `QNN_ROOT` at your own QAIRT install instead; see
[`runtime-android-qnn`](packages/runtime-android-qnn/README.md), including the
[NPU vs CPU trade-off note](packages/runtime-android-qnn/README.md#npu-acceleration-can-be-slower-than-cpu--measure-first).

## Quick start

```ts
import { getOnnxSpeech } from "@react-native-nitro-onnx/speech";

const speech = getOnnxSpeech();
const asr = speech.createOfflineAsr();
await asr.load({ type: "whisper", modelDir, language: "auto" });

const text = await asr.recognizeFile("file:///.../sample.wav");
```

Audio crosses the bridge as zero-copy `ArrayBuffer`, 16 kHz mono f32 PCM.

## Repository layout

```
packages/          the published packages, one directory per npm package
  speech/          engines, plus example/ with one runnable sample per feature
scripts/           native build scripts and the sherpa-onnx source patches they apply
docs/              integration notes (QNN on Android, NPU specifics)
thirdparty/        checked-in headers and binaries that the packages publish
build/             out-of-tree native build trees (gitignored)
```

There is no install step for the repository itself: each package declares its own dependencies,
so `yarn add` from an app is enough.

## Rebuilding the native binaries

Prebuilt binaries are committed inside the packages that publish them. To rebuild them from source:

- `scripts/build-android-libs.sh` builds sherpa-onnx v2.0.3 against the ONNX Runtime binaries
  already committed in `packages/runtime-android*` (`REUSE_ORT=1`, the default — the ORT 1.28.2
  sources are no longer published). Set `ABIS` to build a subset, `SKIP_PLAIN=1` / `SKIP_QNN=1`
  to skip a variant and `QNN_ROOT` for the QNN variant (arm64-v8a only). Dependency tarballs are
  cached in `build/sherpa-deps/` so the configure step does not hit the network, and the patches
  in `scripts/patches/` (QNN C API fields, no-hard-exit on model mismatch, offline dependency
  archives) are applied to the unpacked sherpa tree.
- `scripts/build-ios-libs.sh` rebuilds the three iOS slices (device arm64, simulator arm64,
  simulator x86_64) with the same source tree and refreshes
  `packages/speech/ios/SherpaOnnxC.xcframework`; `scripts/build-ios-split.sh` assembles the
  xcframework and splits the x86_64 simulator half out for the Release asset.

## License

MIT for this repository's own code, with the third-party notices collected in `NOTICE` and in
each package's `THIRD_PARTY_LICENSES`. sherpa-onnx and ONNX Runtime keep their upstream licenses;
the Qualcomm QAIRT runtime is not redistributed.
