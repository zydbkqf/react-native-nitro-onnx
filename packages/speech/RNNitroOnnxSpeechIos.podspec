require "json"

package = JSON.parse(File.read(File.join(__dir__, "package.json")))

Pod::Spec.new do |s|
  s.name         = "RNNitroOnnxSpeechIos"
  s.version      = package["version"]
  s.summary      = package["description"]
  s.license      = package["license"]
  s.authors      = package["author"] || { "Denis Cheung" => "zydbkqf@gmail.com" }
  s.homepage     = package["homepage"]
  s.source       = { :git => package["homepage"], :tag => "v#{s.version}" }
  s.platforms    = { :ios => "15.0" }
  s.static_framework = true

  # `cpp/*` is deliberately non-recursive: the engine sources are flat, and a
  # recursive glob pulls in cpp/tests (test harness + shims) and cpp/build-tests.
  # Excluded files still get project file references, which end up in the target
  # header maps — cpp/tests/shims/TtsModelType.hpp then shadows the generated
  # enum and every TU including Tts.hpp fails with "redefinition".
  # `ios/*` is deliberately non-recursive too: the vendored SherpaOnnxC.xcframework
  # carries its own copy of sherpa-onnx/c-api/c-api.h under
  # SherpaOnnxC.framework/Headers, which would land in the pod target's header map
  # a second time and could shadow thirdparty/sherpa-onnx/include.
  s.source_files = [
    "ios/*.{swift,m,mm,h,hpp,c,cpp}",
    "cpp/*.{h,hpp,c,cpp}",
    "nitrogen/generated/ios/**/*.{swift,m,mm,h,hpp,c,cpp}"
  ]

  s.public_header_files = [
    "nitrogen/generated/ios/**/*.h"
  ]

  s.requires_arc = true

  s.resource_bundles = {
    "NitroOnnxSpeech_Privacy" => ["ios/PrivacyInfo.xcprivacy"],
    "NitroOnnxSpeech_Resources" => ["assets/silero_vad.onnx"]
  }

  # CoreML is required by the CoreML execution provider compiled into
  # libonnxruntime.a: MLModel / MLOptimizationHints are Objective-C symbols
  # resolved from the CoreML framework at link time.
  s.frameworks = "Accelerate", "CoreML"
  s.libraries = "c++"

  # sherpa-onnx 2.0.3 static framework (the 13 sherpa static libs merged per slice).
  s.vendored_frameworks = "ios/SherpaOnnxC.xcframework"

  # ONNX Runtime lives in its own package so speech, vision and text share one copy.
  s.dependency "RNNitroOnnxRuntimeIos"

  s.pod_target_xcconfig = {
    "HEADER_SEARCH_PATHS" => '"$(PODS_TARGET_SRCROOT)/thirdparty/sherpa-onnx/include" "$(PODS_TARGET_SRCROOT)/cpp" "$(PODS_TARGET_SRCROOT)/nitrogen/generated/shared/c++" "$(PODS_TARGET_SRCROOT)/nitrogen/generated/ios"',
    "CLANG_CXX_LANGUAGE_STANDARD" => "c++20",
    "GCC_PREPROCESSOR_DEFINITIONS" => "$(inherited) SHERPA_ONNX_ENABLE_COREML=1"
  }

  load 'nitrogen/generated/ios/NitroOnnxSpeech+autolinking.rb'
  add_nitrogen_files(s)
end
