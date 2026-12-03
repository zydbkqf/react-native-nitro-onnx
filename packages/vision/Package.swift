// swift-tools-version:5.9
import PackageDescription

let package = Package(
  name: "NitroOnnxVision",
  platforms: [
    .iOS(.v15)
  ],
  products: [
    .library(
      name: "NitroOnnxVision",
      type: .static,
      targets: ["NitroOnnxVision"]
    )
  ],
  dependencies: [
    .package(url: "https://github.com/mrousavy/react-native-nitro-modules.git", from: "0.35.8"),
    // The session and integration halves call into core::Session/core::Tensor,
    // and core pulls in runtime-ios for the ONNX Runtime binary. Both path
    // dependencies assume the node_modules/@react-native-nitro-onnx/ layout,
    // the same one CocoaPods sees.
    .package(path: "../core"),
    .package(path: "../core-common")
  ],
  targets: [
    // Swift Package Manager cannot mix Swift and C++ in one target, so the C++/ObjC++
    // half (the image layer, the generated spec and the generated Swift<->C++ bridge)
    // is a clang target and the autolinking stub sits in a Swift target on top.
    .target(
      name: "NitroOnnxVisionCxx",
      dependencies: [
        .product(name: "NitroModules", package: "react-native-nitro-modules"),
        .product(name: "NitroOnnxCore", package: "core"),
        .product(name: "NitroOnnxCoreCommon", package: "core-common")
      ],
      path: ".",
      // `cpp/tests` and `cpp/bench` carry their own main() and test-only shims,
      // and `cpp/internal/scalar_reference.*` is the correctness oracle: SwiftPM
      // has no per-file source list here, so it is excluded rather than compiled
      // into the shipping target. `node_modules` and `lib` are build
      // inputs/outputs, and the Swift stub belongs to the target below.
      // `nitrogen/spm` is the public header tree and must stay in.
      exclude: [
        "cpp/tests",
        "cpp/bench",
        "cpp/internal/scalar_reference.cpp",
        "cpp/internal/scalar_reference.hpp",
        "build",
        "build-session",
        "lib",
        "node_modules",
        "CMakeLists.txt",
        "NitroOnnxVision.podspec",
        "thirdparty",
        "cpp/platform/PlatformDecode.none.cpp",
        "cpp/platform/PlatformDecode.android.cpp",
        "dev",
        "Package.swift",
        "README.md",
        "nitro.json",
        "src",
        "tsconfig.json"
      ],
      sources: [
        "cpp",
        "nitrogen/generated/ios",
        "nitrogen/generated/shared/c++"
      ],
      // Public headers are exposed through `nitrogen/spm/include`: it links
      // `nitro_onnx/` (the hand-written headers) and `NitroOnnxVision/` (the
      // generated ones), which is the prefix other packages include them under.
      //
      // `thirdparty` is excluded: the vendored JPEG/PNG/WebP decoders need the
      // configuration headers their CMake build generates, so this target ships
      // without in-process decoding. On iOS pixels arrive decoded by the
      // platform layer (ImageIO / CVPixelBuffer); the CMake build keeps the
      // codecs for desktop and tests.
      publicHeadersPath: "nitrogen/spm/include",
      cxxSettings: [
        .headerSearchPath("cpp"),
        // Core's public headers arrive as a product dependency, but its tree is
        // rooted at `include` while our sources include "nitro_onnx/core/...",
        // and SwiftPM does not add that root as -I for textual includes.
        .headerSearchPath("../core/include"),
        .headerSearchPath("nitrogen/generated/ios"),
        .headerSearchPath("nitrogen/generated/shared/c++"),
        .define("NITRO_ONNX_VISION_VERSION", to: "\"0.3.16\""),
        .unsafeFlags(["-std=c++20"])
      ],
      linkerSettings: [
        .linkedLibrary("c++"),
        .linkedFramework("ImageIO"),
        .linkedFramework("CoreGraphics"),
        .linkedFramework("Foundation")
      ]
    ),
    .target(
      name: "NitroOnnxVision",
      dependencies: [
        .target(name: "NitroOnnxVisionCxx"),
        .product(name: "NitroModules", package: "react-native-nitro-modules")
      ],
      path: "nitrogen/generated/ios",
      sources: [
        "NitroOnnxVisionAutolinking.swift"
      ],
      // The stub re-exports `margelo.nitro.onnx.session.bridge.swift`, a C++ type
      // from the generated bridge header, so Swift needs C++ interop.
      swiftSettings: [
        .interoperabilityMode(.Cxx)
      ]
    )
  ],
  cxxLanguageStandard: .cxx20
)
