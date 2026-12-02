require "json"

package = JSON.parse(File.read(File.join(__dir__, "package.json")))

Pod::Spec.new do |s|
  s.name         = "NitroOnnxIntegration"
  s.version      = package["version"]
  s.summary      = package["description"]
  s.license      = package["license"]
  s.authors      = package["author"] || { "Denis Cheung" => "zydbkqf@gmail.com" }
  s.homepage     = package["homepage"]
  s.source       = { :git => package["homepage"], :tag => "v#{s.version}" }
  s.platforms    = { :ios => "15.0" }
  s.static_framework = true

  # One translation unit plus its conversion header; `cpp/tests` has a main() and
  # stays out of the pod.
  s.source_files = [
    "cpp/*.{h,hpp,c,cpp}",
    "include/nitro_onnx/integration/*.hpp"
  ]
  s.public_header_files = "include/nitro_onnx/integration/*.hpp"
  s.header_mappings_dir = "include"

  s.requires_arc = true
  s.libraries = "c++"

  # The whole point of this pod: both halves under one target.
  s.dependency "RNNitroOnnxCore"
  s.dependency "NitroOnnxVision"
  s.dependency "NitroOnnxSession"
  s.dependency "NitroOnnxModels"

  s.pod_target_xcconfig = {
    "CLANG_CXX_LANGUAGE_STANDARD" => "c++20",
    "CLANG_CXX_LIBRARY" => "libc++",
    "GCC_PREPROCESSOR_DEFINITIONS" => "$(inherited) NITRO_ONNX_INTEGRATION_BUILD=1"
  }

  load 'nitrogen/generated/ios/NitroOnnxIntegration+autolinking.rb'
  add_nitrogen_files(s)
end
