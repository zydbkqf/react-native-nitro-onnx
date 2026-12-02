require "json"

package = JSON.parse(File.read(File.join(__dir__, "package.json")))

Pod::Spec.new do |s|
  # Named after nitro.json's iosModuleName: integration includes
  # <NitroOnnxVision/HybridImageSpec.hpp>, and CocoaPods exposes public headers
  # under the pod's own name.
  s.name         = "NitroOnnxVision"
  s.version      = package["version"]
  s.summary      = package["description"]
  s.license      = package["license"]
  s.authors      = package["author"] || { "Denis Cheung" => "zydbkqf@gmail.com" }
  s.homepage     = package["homepage"]
  s.source       = { :git => package["homepage"], :tag => "v#{s.version}" }
  s.platforms    = { :ios => "15.0" }
  s.static_framework = true

  # `cpp/internal` is included because the fused kernel and the resampler live
  # there and are called from elsewhere in `cpp`. `thirdparty` is NOT: the vendored
  # codecs are built by CMake (their headers need generated config files, see
  # README); on iOS pixels arrive already decoded by the platform layer.
  s.source_files = [
    "cpp/*.{h,hpp,c,cpp}",
    "cpp/internal/*.{h,hpp,c,cpp}",
    "include/nitro_onnx/vision/*.hpp"
  ]
  s.public_header_files = "include/nitro_onnx/vision/*.hpp"
  s.header_mappings_dir = "include"

  s.requires_arc = true
  s.libraries = "c++"

  s.dependency "RNNitroOnnxCore"

  s.pod_target_xcconfig = {
    "CLANG_CXX_LANGUAGE_STANDARD" => "c++20",
    "CLANG_CXX_LIBRARY" => "libc++",
    "GCC_PREPROCESSOR_DEFINITIONS" => "$(inherited) NITRO_ONNX_VISION_VERSION=\"#{package['version']}\""
  }

  load 'nitrogen/generated/ios/NitroOnnxVision+autolinking.rb'
  add_nitrogen_files(s)
end
