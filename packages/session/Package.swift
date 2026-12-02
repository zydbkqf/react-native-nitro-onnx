// swift-tools-version:5.9
import PackageDescription

let package = Package(
  name: "NitroOnnxSession",
  platforms: [
    .iOS(.v15)
  ],
  products: [
    .library(
      name: "NitroOnnxSession",
      type: .static,
      targets: ["NitroOnnxSession"]
    )
  ],
  dependencies: [
    .package(url: "https://github.com/mrousavy/react-native-nitro-modules.git", from: "0.35.8"),
    // core::Session and the ORT environment singleton. Resolved as a path
    // dependency because both packages are published side by side under
    // node_modules/@react-native-nitro-onnx/, the same layout CocoaPods uses.
    .package(path: "../core"),
    // See core-common: core::TensorView and the native result types live there,
    // so the target must name the product to get its public headers.
    .package(path: "../core-common")
  ],
  targets: [
    // Swift Package Manager cannot mix Swift and C++ in one target, so the C++/ObjC++
    // half (the objects, the generated spec and the generated Swift<->C++ bridge)
    // is a clang target and the autolinking stub sits in a Swift target on top.
    .target(
      name: "NitroOnnxSessionCxx",
      dependencies: [
        .product(name: "NitroModules", package: "react-native-nitro-modules"),
        .product(name: "NitroOnnxCore", package: "core"),
        .product(name: "NitroOnnxCoreCommon", package: "core-common")
      ],
      path: ".",
      // `cpp/tests` carries its own main() and test-only shims, `node_modules`
      // and `lib` are build inputs/outputs, and the Swift stub belongs to the
      // target below. `nitrogen/spm` is the public header tree and must stay in.
      exclude: [
        "cpp/tests",
        "build",
        "build-session",
        "lib",
        "node_modules",
        "CMakeLists.txt",
        "NitroOnnxSession.podspec",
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
      // `nitro_onnx/` (the hand-written headers) and `NitroOnnxSession/` (the
      // generated ones), which is the prefix other packages include them under.
      publicHeadersPath: "nitrogen/spm/include",
      cxxSettings: [
        .headerSearchPath("cpp"),
        .headerSearchPath("nitrogen/generated/ios"),
        .headerSearchPath("nitrogen/generated/shared/c++"),
        .define("NITRO_ONNX_SESSION_BUILD", to: "1"),
        .unsafeFlags(["-std=c++20"])
      ],
      linkerSettings: [
        .linkedLibrary("c++")
      ]
    ),
    .target(
      name: "NitroOnnxSession",
      dependencies: [
        .target(name: "NitroOnnxSessionCxx"),
        .product(name: "NitroModules", package: "react-native-nitro-modules")
      ],
      path: "nitrogen/generated/ios",
      sources: [
        "NitroOnnxSessionAutolinking.swift"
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
