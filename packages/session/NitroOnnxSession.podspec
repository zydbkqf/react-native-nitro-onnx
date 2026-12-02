require "json"

package = JSON.parse(File.read(File.join(__dir__, "package.json")))

Pod::Spec.new do |s|
  # Named after nitro.json's iosModuleName, not after the RNNitroOnnx* family:
  # generated headers are included as <NitroOnnxSession/...> by the packages that
  # compose this one, and CocoaPods exposes public headers under the pod's name.
  s.name         = "NitroOnnxSession"
  s.version      = package["version"]
  s.summary      = package["description"]
  s.license      = package["license"]
  s.authors      = package["author"] || { "Denis Cheung" => "zydbkqf@gmail.com" }
  s.homepage     = package["homepage"]
  s.source       = { :git => package["homepage"], :tag => "v#{s.version}" }
  s.platforms    = { :ios => "15.0" }
  s.static_framework = true

  # The session's five C++ entry points: the JS module, the session objects, the
  # native handle over core::Session and its accessor. `cpp/tests` holds a main()
  # and must stay out, so the glob is deliberately flat.
  s.source_files = [
    "cpp/*.{h,hpp,c,cpp}",
    "include/nitro_onnx/session/*.hpp"
  ]
  s.public_header_files = "include/nitro_onnx/session/*.hpp"
  s.header_mappings_dir = "include"

  s.requires_arc = true
  s.libraries = "c++"

  # core::Session, core::Tensor and the ORT environment singleton live here.
  s.dependency "RNNitroOnnxCore"

  s.pod_target_xcconfig = {
    "HEADER_SEARCH_PATHS" => '"$(inherited)"',
    "CLANG_CXX_LANGUAGE_STANDARD" => "c++20",
    "CLANG_CXX_LIBRARY" => "libc++",
    "GCC_PREPROCESSOR_DEFINITIONS" => "$(inherited) NITRO_ONNX_SESSION_BUILD=1"
  }

  load 'nitrogen/generated/ios/NitroOnnxSession+autolinking.rb'
  add_nitrogen_files(s)
end
