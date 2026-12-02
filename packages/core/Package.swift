// swift-tools-version:5.9
import PackageDescription

let package = Package(
  name: "NitroOnnxCore",
  platforms: [
    .iOS(.v15)
  ],
  products: [
    .library(
      name: "NitroOnnxCore",
      type: .static,
      targets: ["NitroOnnxCore"]
    )
  ],
  dependencies: [
    // ONNX Runtime is the binary package the app links; core only wraps its C API.
    .package(path: "../runtime-ios"),
    // dtype, errors, parallel helpers and the tensor view type: shared with
    // vision, which must not resolve the runtime package at all.
    .package(path: "../core-common")
  ],
  targets: [
    .target(
      name: "NitroOnnxCore",
      dependencies: [
        .product(name: "NitroOnnxRuntimeIos", package: "runtime-ios"),
        .product(name: "NitroOnnxCoreCommon", package: "core-common")
      ],
      path: ".",
      exclude: [
        "cpp/tests",
        // These moved to core-common; listing them keeps SwiftPM from compiling
        // the same translation unit into both products.
        "cpp/DtypeNames.cpp",
        "cpp/Error.cpp",
        "cpp/NativeVersion.cpp",
        "cpp/Parallel.cpp",
        "cpp/TensorView.cpp",
        "CMakeLists.txt",
        "RNNitroOnnxCore.podspec",
        "Package.swift",
        "README.md",
        "manifest.json",
        "THIRD_PARTY_LICENSES",
      ],
      sources: [
        "cpp"
      ],
      publicHeadersPath: "include",
      cxxSettings: [
        .headerSearchPath("cpp"),
        .headerSearchPath("thirdparty/onnxruntime/include"),
        .headerSearchPath("../core-common/include"),
        .define("NITRO_ONNX_CORE_BUILD", to: "1"),
        .unsafeFlags(["-std=c++20"])
      ]
    )
  ]
)
