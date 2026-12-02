require "json"

package = JSON.parse(File.read(File.join(__dir__, "package.json")))

Pod::Spec.new do |s|
  s.name         = "NitroOnnxModels"
  s.version      = package["version"]
  s.summary      = package["description"]
  s.license      = package["license"]
  s.authors      = package["author"] || { "Denis Cheung" => "zydbkqf@gmail.com" }
  s.homepage     = package["homepage"]
  s.source       = { :git => package["homepage"], :tag => "v#{s.version}" }
  s.platforms    = { :ios => "15.0" }
  s.static_framework = true

  # One translation unit plus its header. `cpp/tests` has a main() and stays out.
  s.source_files = [
    "cpp/*.{h,hpp,c,cpp}",
    "include/nitro_onnx/models/*.hpp"
  ]
  s.public_header_files = "include/nitro_onnx/models/*.hpp"
  s.header_mappings_dir = "include"

  s.requires_arc = true
  s.libraries = "c++"

  # The task layer sits on top of Vision and never on top of ONNX Runtime:
  # depending on the runtime pod here would drag ORT into an app that only
  # preprocesses images, which is exactly the boundary core-common exists to
  # keep. Integration and Session are added at P3-5 with the first inference call.
  s.dependency "NitroOnnxVision"
  s.dependency "RNNitroOnnxCoreCommon"

  s.pod_target_xcconfig = {
    "CLANG_CXX_LANGUAGE_STANDARD" => "c++20",
    "CLANG_CXX_LIBRARY" => "libc++",
    "GCC_PREPROCESSOR_DEFINITIONS" => "$(inherited) NITRO_ONNX_MODELS_BUILD=1"
  }
end
