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
    .package(url: "https://github.com/mrousavy/react-native-nitro-modules.git", from: "0.35.8")
  ],
  targets: [
    .target(
      name: "NitroOnnxSpeech",
      dependencies: [
        .product(name: "NitroModules", package: "react-native-nitro-modules"),
        .target(name: "SherpaOnnx")
      ],
      path: ".",
      // cpp/tests holds two translation units with their own main() plus test-only
      // shims (cpp/tests/shims/TtsModelType.hpp) that would shadow the generated
      // enum; the podspec already excludes it for the same reason. cpp/build-tests
      // is the out-of-tree CMake build dir of scripts/test-cpp.js.
      exclude: ["node_modules", "cpp/tests", "cpp/build-tests"],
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
    .binaryTarget(
      name: "SherpaOnnx",
      path: "thirdparty/sherpa-onnx/ios/SherpaOnnxC.xcframework"
    )
  ],
  cxxLanguageStandard: .cxx20
)
