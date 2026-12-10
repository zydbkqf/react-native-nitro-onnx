Pod::Spec.new do |s|
  s.name         = "RNNitroOnnxRuntimeIos"
  s.version      = "0.3.18"
  s.summary      = "ONNX Runtime 1.28.2 static xcframework (CPU + CoreML) for react-native-nitro-onnx"
  s.license      = { :type => "MIT" }
  s.authors      = { "Denis Cheung" => "zydbkqf@gmail.com" }
  s.homepage     = "https://github.com/zydbkqf/react-native-nitro-onnx"
  s.source       = { :git => "https://github.com/zydbkqf/react-native-nitro-onnx", :tag => "v#{s.version}" }
  s.platforms    = { :ios => "15.0" }

  s.vendored_frameworks = "ios/onnxruntime.xcframework"
  s.static_framework    = true
  s.libraries           = "c++"

  # Required-reason manifests attach to the framework's own bundle, so this
  # ships beside the xcframework rather than inside it (the upstream binary is
  # frozen and cannot be rewritten). onnxruntime neither tracks the user nor
  # collects data, and the required-reason APIs it calls are all C/C++ (stat,
  # not NSFileModificationDate), so the AccessedAPITypes list stays empty.
  s.resource_bundles = {
    "NitroOnnxRuntimeIos_Privacy" => ["ios/PrivacyInfo.xcprivacy"]
  }
end
