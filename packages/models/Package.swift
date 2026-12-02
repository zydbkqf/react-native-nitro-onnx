// swift-tools-version:5.9
import PackageDescription

let package = Package(
  name: "NitroOnnxModels",
  platforms: [
    .iOS(.v15)
  ],
  products: [
    .library(
      name: "NitroOnnxModels",
      type: .static,
      targets: ["NitroOnnxModels"]
    )
  ],
  dependencies: [
    // Only what this package consumes today: the preprocessor and the ORT-free
    // half of core. Integration and Session join the list at P3-5, when the
    // first inference call makes runOnImage a real dependency.
    .package(path: "../vision"),
    .package(path: "../core-common")
  ],
  targets: [
    // C++ only for now: there is no Nitro module here until the JavaScript face
    // lands, so no Swift stub and no NitroModules dependency yet.
    .target(
      name: "NitroOnnxModels",
      dependencies: [
        .product(name: "NitroOnnxVision", package: "vision"),
        .product(name: "NitroOnnxCoreCommon", package: "core-common")
      ],
      path: ".",
      // `cpp/tests` carries its own main(), and the build inputs/outputs and the
      // package metadata are not sources.
      exclude: [
        "cpp/tests",
        "build",
        "build-models",
        "lib",
        "node_modules",
        "CMakeLists.txt",
        "NitroOnnxModels.podspec",
        "Package.swift",
        "README.md",
        "dev"
      ],
      sources: [
        "cpp"
      ],
      publicHeadersPath: "include",
      cxxSettings: [
        .headerSearchPath("include"),
        .define("NITRO_ONNX_MODELS_BUILD", to: "1"),
        .unsafeFlags(["-std=c++20"])
      ]
    )
  ],
  cxxLanguageStandard: .cxx20
)
