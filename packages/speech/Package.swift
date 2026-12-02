// swift-tools-version:5.9
import PackageDescription

let package = Package(
  name: "NitroOnnxSpeech",
  platforms: [
    .iOS(.v15)
  ],
  products: [
    .library(
      name: "NitroOnnxSpeech",
      type: .static,
      targets: ["NitroOnnxSpeech"]
    )
  ],
  dependencies: [
    .package(url: "https://github.com/mrousavy/react-native-nitro-modules.git", from: "0.35.8"),
    // ONNX Runtime is a separate binary package. It is resolved as a local path
    // dependency because both packages are published side by side under
    // node_modules/@react-native-nitro-onnx/ (the same layout CocoaPods uses via
    // s.dependency). Without it the target has ~111 undefined _Ort* symbols.
    .package(path: "../runtime-ios")
  ],
  targets: [
    // Swift Package Manager does not allow one target to mix Swift with C/C++,
    // so the C++/Objective-C++ half (engine sources, the Nitro glue and the
    // generated Swift<->C++ bridge) is its own clang target, and the generated
    // Swift autolinking stub sits in a second target on top of it. CocoaPods
    // keeps building everything as a single target, as before.
    .target(
      name: "NitroOnnxSpeechCxx",
      dependencies: [
        .product(name: "NitroModules", package: "react-native-nitro-modules"),
        .product(name: "NitroOnnxRuntimeIos", package: "runtime-ios"),
        .target(name: "SherpaOnnxC")
      ],
      path: ".",
      // cpp/tests holds two translation units with their own main() plus test-only
      // shims (cpp/tests/shims/TtsModelType.hpp) that would shadow the generated
      // enum; the podspec excludes it for the same reason. cpp/build-tests is the
      // out-of-tree CMake build dir of scripts/test-cpp.js. The autolinking stub
      // is the only Swift file in this tree and belongs to the Swift target below.
      exclude: [
        "cpp/tests",
        "cpp/build-tests",
        "ios/SherpaOnnxC.xcframework",
        "nitrogen/generated/ios/NitroOnnxSpeechAutolinking.swift"
      ],
      sources: [
        "ios",
        "cpp",
        "nitrogen/generated/ios"
      ],
      publicHeadersPath: "nitrogen/generated/ios",
      cxxSettings: [
        .headerSearchPath("cpp"),
        .headerSearchPath("thirdparty/sherpa-onnx/include"),
        .headerSearchPath("nitrogen/generated/shared/c++"),
        .headerSearchPath("nitrogen/generated/ios"),
        .define("SHERPA_ONNX_ENABLE_TTS", to: "1"),
        .define("SHERPA_ONNX_ENABLE_SPEAKER_DIARIZATION", to: "1")
      ],
      linkerSettings: [
        .linkedLibrary("c++"),
        .linkedFramework("Accelerate"),
        .linkedFramework("CoreML")
      ]
    ),
    .target(
      name: "NitroOnnxSpeech",
      dependencies: [
        .target(name: "NitroOnnxSpeechCxx"),
        .product(name: "NitroModules", package: "react-native-nitro-modules")
      ],
      path: "nitrogen/generated/ios",
      sources: [
        "NitroOnnxSpeechAutolinking.swift"
      ],
      // The stub re-exports `margelo.nitro.onnx.speech.bridge.swift`, a C++ type
      // from the generated bridge header, so Swift needs C++ interop.
      swiftSettings: [
        .interoperabilityMode(.Cxx)
      ]
    ),
    .binaryTarget(
      name: "SherpaOnnxC",
      path: "ios/SherpaOnnxC.xcframework"
    )
  ],
  cxxLanguageStandard: .cxx20
)
