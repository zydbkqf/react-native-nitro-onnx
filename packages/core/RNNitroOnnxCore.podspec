require "json"

package = JSON.parse(File.read(File.join(__dir__, "package.json")))

Pod::Spec.new do |s|
  s.name         = "RNNitroOnnxCore"
  s.version      = package["version"]
  s.summary      = package["description"]
  s.license      = package["license"]
  s.authors      = package["author"] || { "Denis Cheung" => "zydbkqf@gmail.com" }
  s.homepage     = package["homepage"]
  s.source       = { :git => package["homepage"], :tag => "v#{s.version}" }
  s.platforms    = { :ios => "15.0" }
  s.static_framework = true

  # This pod is its own target on purpose. If every consumer compiled the
  # sources into its own static library, the app would link two copies of
  # core::Session and the ONNX Runtime environment singleton would be duplicated.
  # The ORT-free half (dtype, errors, parallel helpers, tensor views) is built as
  # a separate CMake target inside this package, not as another pod.
  s.source_files = [
    "include/nitro_onnx/core/*.hpp",
    "include/nitro_onnx/session/*.hpp",
    "cpp/*.{hpp,cpp}",
    "cpp/common/*.{hpp,cpp}",
    "cpp/session/*.{hpp,cpp}",
    "cpp/internal/*.{hpp,cpp}"
  ]
  s.public_header_files = [
    "include/nitro_onnx/core/*.hpp",
    "include/nitro_onnx/session/*.hpp"
  ]
  s.header_mappings_dir = "include"

  s.requires_arc = true

  # ONNX Runtime is linked through its binary pod; CoreML and Accelerate are the
  # frameworks its Apple slices resolve against.
  s.frameworks = "Accelerate", "CoreML"
  s.libraries = "c++"

  s.dependency "RNNitroOnnxRuntimeIos"

  s.pod_target_xcconfig = {
    "HEADER_SEARCH_PATHS" => '"$(inherited) $(PODS_TARGET_SRCROOT)/include" "$(PODS_TARGET_SRCROOT)/cpp" "$(PODS_TARGET_SRCROOT)/thirdparty/onnxruntime/include"',
    "CLANG_CXX_LANGUAGE_STANDARD" => "c++20",
    "CLANG_CXX_LIBRARY" => "libc++",
    "DEFINES_MODULE" => "YES",
    "GCC_PREPROCESSOR_DEFINITIONS" => "$(inherited) NITRO_ONNX_CORE_BUILD=1",
    # xcconfig strips plain quotes from macros; the version has to reach the
    # compiler as an escaped C literal.
    "OTHER_CFLAGS" => "$(inherited) -DNITRO_ONNX_NATIVE_API_VERSION=\\\"#{package['version']}\\\""
  }
end
