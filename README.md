# react-native-nitro-onnx

A group of React Native [Nitro Modules](https://nitro.margelo.com) packages for on-device
ONNX inference, covering two domains today: the [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx)
speech engines, and a vision pipeline that runs ONNX models over camera frames without a
round trip through JavaScript. Both sit on the same ONNX Runtime core.

One npm package would be ~200 MB unpacked on iOS and ~100 MB on Android — npm refuses anything
above 256 MB, and the accelerator builds cannot be mixed (QNN and NNAPI cannot live in the same
`libonnxruntime.so`). So the group is split: one code package per domain, one binary package per
platform and execution-provider variant.

Every internal dependency is pinned to an exact version — no `^`, no `>=`, no range of any kind —
because the JS, the C++ and the `.so` files have to come from one combination a caret cannot
guarantee. What the pins are *not* is a single shared version number: a package's own version moves
when its contents move, so `text` can sit at `0.3.18` while it pins `core@0.3.19`, and
`runtime-ios` stays at `0.3.18` while the code packages that use it have moved on. The invariant is
that every pin names a package that exists at that package's own version, and it is checked rather
than asserted:

```bash
node scripts/check-versions.mjs             # exact, self-consistent pins
node scripts/check-versions.mjs --registry  # plus: is that version actually on npm
```

Publish order follows from it: the binary packages (`runtime-*`, `speech-android*`) first, then the
code packages that pin them. A code package published ahead of its runtime pins a version `npm i`
cannot resolve, and the `--registry` pass is what says so before the tarball goes out.

## Packages

| Package | Contents | Platforms |
| --- | --- | --- |
| [`@react-native-nitro-onnx/core`](packages/core/README.md) | C++ runtime layer — environment, session, tensor, metadata, EP selection; no JS, linked by vision/text | iOS, Android |
| [`@react-native-nitro-onnx/vision`](packages/vision/README.md) | image decode, pixel formats, geometry and preprocessing, plus the task layer on top — detection, OCR, segmentation, embedding; pixels in, results out | iOS, Android |
| [`@react-native-nitro-onnx/vision-camera`](packages/vision-camera/README.md) | camera capture and the frame bridge — AVCaptureSession / CameraX frames reach the vision pipeline on native threads, with the overlay drawn without JS | iOS, Android |
| [`@react-native-nitro-onnx/speech`](packages/speech/README.md) | sherpa-onnx engines — TypeScript specs, C++ glue, Kotlin/Swift wiring, iOS sherpa binary | iOS, Android |
| [`@react-native-nitro-onnx/speech-android`](packages/speech-android/README.md) | prebuilt `libsherpa-onnx-{c,cxx}-api.so`, 4 ABIs (CPU, NNAPI on arm64-v8a) | Android |
| [`@react-native-nitro-onnx/speech-android-qnn`](packages/speech-android-qnn/README.md) | the same sherpa `.so` files, arm64-v8a, QNN build | Android |
| [`@react-native-nitro-onnx/runtime-ios`](packages/runtime-ios/README.md) | ONNX Runtime 1.28.2 `onnxruntime.xcframework` (CPU + CoreML + XNNPACK) | iOS |
| [`@react-native-nitro-onnx/runtime-android`](packages/runtime-android/README.md) | ONNX Runtime 1.28.2 `libonnxruntime.so` (CPU; NNAPI + XNNPACK on arm64-v8a) | Android |
| [`@react-native-nitro-onnx/runtime-android-qnn`](packages/runtime-android-qnn/README.md) | ONNX Runtime 1.28.2 `libonnxruntime.so` (QNN + XNNPACK, no NNAPI), plus the QAIRT copy tasks | Android |

Engine coverage in `speech`: ASR (offline and streaming, hotword biasing), TTS, VAD, keyword
spotting, voice cloning, speaker identification and diarization, spoken language identification,
speech enhancement, audio tagging, source separation, forced alignment and punctuation. Details,
model requirements and per-engine examples live in the [speech README](packages/speech/README.md)
and its [`docs/examples/`](packages/speech/docs/examples) directory.

`vision` covers JPEG/PNG/WebP decode and the usual pixel formats (I420, NV12, NV21, RGBA...) into
`core::Tensor`, plus a task layer for detection, OCR and segmentation. `vision-camera` is the camera
half: it owns the capture session and hands frames to that pipeline on native threads, so a frame
never becomes a JavaScript `ArrayBuffer`. Details are in the
[vision README](packages/vision/README.md) and [vision-camera README](packages/vision-camera/README.md).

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
NDK 26, Android minSdk 24, iOS 15.0+. `@react-native-nitro-onnx/vision-camera` is the exception:
its `CameraView` uses view-level callbacks, so that package alone needs >= 0.37.0 while the
detector, OCR and speech packages keep running on 0.35.8. Prebuilt binaries ship inside the
packages, so nothing is downloaded or compiled at install time.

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

MIT for this repository's own code. Third-party notices are kept per package — each one that
vendors something ships a `NOTICE` beside a `THIRD_PARTY_LICENSES/` directory holding the license
texts, so an installed package carries its own attribution. sherpa-onnx and ONNX Runtime keep their
upstream licenses; the Qualcomm QAIRT runtime is not redistributed.
