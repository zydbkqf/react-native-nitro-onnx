// swift-tools-version:5.9
import PackageDescription

let package = Package(
  name: "NitroOnnxIntegration",
  platforms: [
    .iOS(.v15)
  ],
  products: [
    .library(
      name: "NitroOnnxIntegration",
      type: .static,
      targets: ["NitroOnnxIntegration"]
    )
  ],
  dependencies: [
    .package(url: "https://github.com/mrousavy/react-native-nitro-modules.git", from: "0.35.8"),
    // The two halves this package exists to compose. Path dependencies because
    // the packages are published side by side under node_modules/@react-native-nitro-onnx/.
    .package(path: "../session"),
    .package(path: "../vision"),
    // integration itself includes core/tensor_view.hpp and the native result
    // types, which live in the ORT-free half.
    .package(path: "../core-common"),
    // The decode driver returns models types, so the task layer is on this
    // package's public interface.
    .package(path: "../models")
  ],
  targets: [
    // Swift Package Manager cannot mix Swift and C++ in one target, so the C++/ObjC++
    // half (the module, the generated spec and the generated Swift<->C++ bridge)
    // is a clang target and the autolinking stub sits in a Swift target on top.
    .target(
      name: "NitroOnnxIntegrationCxx",
      dependencies: [
        .product(name: "NitroModules", package: "react-native-nitro-modules"),
        .product(name: "NitroOnnxSession", package: "session"),
        .product(name: "NitroOnnxVision", package: "vision"),
        .product(name: "NitroOnnxCoreCommon", package: "core-common"),
        .product(name: "NitroOnnxModels", package: "models")
      ],
      path: ".",
      // `cpp/tests` carries its own main(), `node_modules` and `lib-test` are
      // build inputs/outputs, and the Swift stub belongs to the target below.
      exclude: [
        "cpp/tests",
        "build",
        "build-integration-bind",
        "lib",
        "lib-test",
        "node_modules",
        "CMakeLists.txt",
        "NitroOnnxIntegration.podspec",
        "Package.swift",
        "README.md",
        "nitro.json",
        "src",
        "test",
        "tsconfig.json",
        "tsconfig.test.json"
      ],
      sources: [
        "cpp",
        "nitrogen/generated/ios",
        "nitrogen/generated/shared/c++"
      ],
      // `nitrogen/spm/include` links `nitro_onnx/` and `NitroOnnxIntegration/`;
      // the cross-package specs come from the dependencies' own public headers,
      // which expose them as `NitroOnnxSession/` and `NitroOnnxVision/`.
      publicHeadersPath: "nitrogen/spm/include",
      cxxSettings: [
        .headerSearchPath("cpp"),
        .headerSearchPath("nitrogen/generated/ios"),
        .headerSearchPath("nitrogen/generated/shared/c++"),
        .define("NITRO_ONNX_INTEGRATION_BUILD", to: "1"),
        .unsafeFlags(["-std=c++20"])
      ],
      linkerSettings: [
        .linkedLibrary("c++")
      ]
    ),
    .target(
      name: "NitroOnnxIntegration",
      dependencies: [
        .target(name: "NitroOnnxIntegrationCxx"),
        .product(name: "NitroModules", package: "react-native-nitro-modules")
      ],
      path: "nitrogen/generated/ios",
      sources: [
        "NitroOnnxIntegrationAutolinking.swift"
      ],
      swiftSettings: [
        .interoperabilityMode(.Cxx)
      ]
    )
  ],
  cxxLanguageStandard: .cxx20
)
