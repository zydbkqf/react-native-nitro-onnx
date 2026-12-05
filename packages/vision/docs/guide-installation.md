# Installation and Platform Configuration

## Requirements

| Component | Floor |
| --- | --- |
| React Native | `>= 0.78.0` |
| React | compatible with the RN version |
| `react-native-nitro-modules` | `>= 0.35.8` |
| iOS | 15.0 |
| Android | minSdk 24 (ONNX Runtime prebuilt floor); compileSdk 35+ |
| Android ABIs | `arm64-v8a`, `armeabi-v7a`, `x86`, `x86_64` |

## Install

```sh
npm install @react-native-nitro-onnx/vision
# or
yarn add @react-native-nitro-onnx/vision
```

The companion `core`, `runtime-android` and `runtime-ios` packages are regular
dependencies pinned to the same release; you do not install them separately for
ordinary use.

### iOS

Run CocoaPods from the app directory with Bundler:

```sh
bundle exec pod install
```

The vision pod hosts the Nitro module and links the iOS ONNX Runtime framework.
No extra `Podfile` entries are required for the default CPU build.

SwiftPM (`Package.swift`) is kept for the monorepo layout: its `core` dependency
is a local path reference that assumes the `node_modules/@react-native-nitro-onnx/`
sibling arrangement CocoaPods sees. Standalone SwiftPM resolution from an installed
package is **not** a supported install path; use CocoaPods for iOS distribution.

### Android

The Gradle module exposes the prebuilt `.so` files through `sourceSets.main.jniLibs`;
do not point your app module at individual ABI folders or apply the QNN plugin a
second time.

## Optional Qualcomm HTP (Android)

`runtime-android-qnn` is an opt-in package and is **not** installed automatically.
Add it only when you want the Qualcomm HTP EP:

- Set `QNN_ROOT` and install `runtime-android-qnn`.
- On this configuration the `arm64-v8a` ORT library comes from the QNN package
  (which also contains the CPU provider, so unsupported SoCs fall back instead of
  failing); the other three ABIs come from `runtime-android`.
- `-PnitroOnnxForcePlainArm64=true` keeps the plain `arm64-v8a` build even when the
  QNN package is present.

## Optional providers

- CoreML (iOS), XNNPACK, NNAPI and QNN are optional/experimental on their
  platforms. CPU is the guaranteed default path.
- Provider selection is configured per session via `provider` (shorthand) or
  `session.executionProviders` (ordered chain with options).

## Verifying a clean install

After install in a fresh template, the first end-to-end check is: load one model,
decode one image, run one inference, and read a result back. Repeat the check on
a clean install and after an upgrade before shipping.
