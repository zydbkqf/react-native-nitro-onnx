// swift-tools-version:5.9
import PackageDescription

let package = Package(
  name: "NitroOnnxRuntimeIos",
  platforms: [
    .iOS(.v15)
  ],
  products: [
    .library(
      name: "NitroOnnxRuntimeIos",
      targets: ["onnxruntime"]
    )
  ],
  targets: [
    .binaryTarget(
      name: "onnxruntime",
      path: "ios/onnxruntime.xcframework"
    )
  ]
)
