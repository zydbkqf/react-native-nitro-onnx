// swift-tools-version:5.9
import PackageDescription

// The ORT-free half of core. Vision depends on this product alone, so an image
// build never resolves the ONNX Runtime binary package.
let package = Package(
  name: "NitroOnnxCoreCommon",
  platforms: [
    .iOS(.v15)
  ],
  products: [
    .library(
      name: "NitroOnnxCoreCommon",
      type: .static,
      targets: ["NitroOnnxCoreCommon"]
    )
  ],
  targets: [
    .target(
      name: "NitroOnnxCoreCommon",
      path: ".",
      exclude: [
        "cpp/tests",
        "cmake",
        "CMakeLists.txt",
        "RNNitroOnnxCoreCommon.podspec",
        "package.json",
        "Package.swift",
        "README.md"
      ],
      sources: [
        "cpp"
      ],
      publicHeadersPath: "include",
      cxxSettings: [
        .headerSearchPath("cpp"),
        .define("NITRO_ONNX_CORE_BUILD", to: "1"),
        .unsafeFlags(["-std=c++20"])
      ]
    )
  ],
  cxxLanguageStandard: .cxx20
)
