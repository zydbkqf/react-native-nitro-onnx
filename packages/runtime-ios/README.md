# @react-native-nitro-onnx/runtime-ios

ONNX Runtime 1.28.2 static xcframework (CPU + CoreML + XNNPACK) used by `react-native-nitro-onnx`.

- Target: iOS 15.0+, arm64 device and arm64/x86_64 simulator (npm ships the arm64 simulator slice; see below for Intel Macs)
- Providers: `cpu`, `coreml`, `xnnpack`
- No JavaScript code, no autolinking entry. Ships both a podspec and a `Package.swift`.

CocoaPods:

```ruby
pod 'RNNitroOnnxRuntimeIos', :path => '../node_modules/@react-native-nitro-onnx/runtime-ios'
```

Swift Package Manager (local path dependency; `Package.swift` exposes one product,
`NitroOnnxRuntimeIos`, backed by the `onnxruntime` binary target):

```swift
dependencies: [
    .package(path: "../node_modules/@react-native-nitro-onnx/runtime-ios")
]
```

A local `path:` binary target only works for path dependencies. Publishing this as a
registry-hosted SPM package means moving the binary target to a `.zip` URL with a
`checksum:`, which is a separate release job.

The binary is built from ORT 1.28.2 with `--use_coreml --use_xnnpack` into `build-core-ort/ios-xnnpack-15/framework_out/onnxruntime.xcframework`;
see `manifest.json` for the exact build inputs.

## Intel and x86_64 simulator slices

npm ships an **arm64-only** simulator slice: the `ios-arm64_x86_64-simulator` folder keeps
its name (that is what Xcode's `Info.plist` expects) but the archive inside is thinned to
arm64, which saves about 52 MB per install. The x86_64 half lives in a GitHub Release
asset listed in `manifest.json` under `simulatorX86_64`.

The package's `postinstall` (`scripts/sim-x86_64.cjs`) downloads that asset, checks the
sha256, and merges it back with `lipo -create` whenever the machine may build for the
Intel simulator: an Intel host, `NITRO_ONNX_ARCH=intel`, or an installed Xcode SDK whose
`iphonesimulator` target still lists x86_64 (on Apple Silicon this is the case for
`-destination 'generic/platform=iOS Simulator'`, which compiles both archs). Set
`NITRO_ONNX_ARCH=arm64` to skip it deliberately. It is idempotent; on Intel a failed
download stops the install and prints the URL plus the manual `lipo` command, while on
Apple Silicon it only warns (plain arm64 builds still work).

Installs made with `--ignore-scripts` (or `NITRO_ONNX_SKIP_POSTINSTALL=1`) never get the
Intel slice; run `node node_modules/@react-native-nitro-onnx/<package>/scripts/sim-x86_64.cjs`
once after installing, or merge by hand from the release asset.

## coreml is not automatically faster — measure first

This package builds `coreml` in, but it is opt-in and it is not a default win. CoreML is
partition-based: unsupported operators stay on CPU, and every partition boundary costs a
tensor copy plus a CoreML cross-boundary round trip on the main session. A streaming model
crosses those boundaries many times per second, so the fixed cost per call can dwarf the
compute it offloads — the same failure mode as QNN on Android.

If you do target the ANE, Apple recommends MLProgram / float16, and the ANE is happiest
with large batches, which a streaming decoder never has. Treat every CoreML number as
unverified until you measure it on the target device — the simulator does not run the
Neural Engine at all.

Before shipping `provider: "coreml"`, take a CPU baseline:

1. Pass `provider: "cpu"` explicitly (it is also the default, but be explicit so the result is
   unambiguous).
2. Same audio, same models, same decoding options; record wall-clock time **and** the
   transcript — quantized or float16 CoreML graphs are often faster but less accurate, and
   both effects ship together.
3. Break the time down per component (encoder / decoder / joiner call count and per-call
   latency). If the per-call overhead dominates the total, whole-model offload is the wrong
   choice; consider encoder-only offload, and only if the encoder's CoreML per-call latency
   really beats CPU.
4. Warm up before timing: the first session creation compiles the CoreML graph (and
   CoreML caches the compiled graph per-process), which adds noticeable start-up time
   that must not be averaged into steady-state latency.
5. Keep the verdict in the app — make the provider an explicit constant with the measured
   numbers and the device name in a comment, so nobody re-runs the same experiment later.

## Privacy manifest

`ios/PrivacyInfo.xcprivacy` ships with the CocoaPods pod (`NitroOnnxRuntimeIos_Privacy`
resource bundle) and is part of the npm tarball. It declares no tracking, no collected
data and no required-reason APIs: onnxruntime's file access goes through C/C++ `stat`,
not the Objective-C APIs that trigger `ITMS-91053`. Swift Package Manager binary targets
cannot carry resources, so a SwiftPM consumer has to supply the manifest in its own
bundle.
