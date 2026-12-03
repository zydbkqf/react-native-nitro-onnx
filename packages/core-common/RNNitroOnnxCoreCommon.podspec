require "json"

package = JSON.parse(File.read(File.join(__dir__, "package.json")))

Pod::Spec.new do |s|
  # The ORT-free half of core, and the pod vision depends on. Keeping it separate
  # is the point: a project that only preprocesses images must not pull ONNX
  # Runtime (headers, binary, CoreML, Accelerate) into its build.
  s.name         = "RNNitroOnnxCoreCommon"
  s.version      = package["version"]
  s.summary      = package["description"]
  s.license      = package["license"]
  s.authors      = package["author"] || { "Denis Cheung" => "zydbkqf@gmail.com" }
  s.homepage     = package["homepage"]
  s.source       = { :git => package["homepage"], :tag => "v#{s.version}" }
  s.platforms    = { :ios => "15.0" }
  s.static_framework = true

  s.source_files = [
    "include/nitro_onnx/core/*.hpp",
    "cpp/*.cpp"
  ]
  s.public_header_files = "include/nitro_onnx/core/*.hpp"
  s.header_mappings_dir = "include"

  s.requires_arc = true
  s.libraries = "c++"

  s.pod_target_xcconfig = {
    "HEADER_SEARCH_PATHS" => '"$(inherited) $(PODS_TARGET_SRCROOT)/include" "$(PODS_TARGET_SRCROOT)/cpp"',
    "CLANG_CXX_LANGUAGE_STANDARD" => "c++20",
    "CLANG_CXX_LIBRARY" => "libc++",
    "DEFINES_MODULE" => "YES",
    "GCC_PREPROCESSOR_DEFINITIONS" => "$(inherited) NITRO_ONNX_CORE_BUILD=1",
    # xcconfig strips plain quotes, so the version string goes in as an escaped
    # C string literal; GCC_PREPROCESSOR_DEFINITIONS would yield 0.3.16 unquoted.
    "OTHER_CFLAGS" => "$(inherited) -DNITRO_ONNX_NATIVE_API_VERSION=\\\"#{package['version']}\\\"",
  }
end
