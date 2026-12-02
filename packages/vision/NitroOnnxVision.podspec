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

  # The production translation units are listed one by one, mirroring
  # VISION_SOURCES in CMakeLists.txt. An internal/*.cpp glob used to drag in
  # scalar_reference.cpp, which is the correctness oracle: it must be linked only
  # into the reference tests, never into a shipping binary. `cpp/bench` and
  # `cpp/tests` carry their own main() and are out for the same reason.
  # `thirdparty` is NOT included: the vendored codecs are built by CMake (their
  # headers need generated config files, see README); on iOS pixels arrive
  # already decoded by the platform layer.
  s.source_files = [
    "cpp/*.{h,hpp}",
    "cpp/internal/*.{h,hpp}",
    "cpp/Error.cpp",
    "cpp/ImageBuffer.cpp",
    "cpp/ImageGeometry.cpp",
    "cpp/PixelFormat.cpp",
    "cpp/PreprocessPlan.cpp",
    "cpp/TensorBuffer.cpp",
    "cpp/internal/allocation_probe.cpp",
    "cpp/internal/fused_kernel.cpp",
    "cpp/internal/resample.cpp",
    "cpp/internal/yuv.cpp",
    "cpp/internal/yuv_color.cpp",
    "cpp/NativeAccess.cpp",
    # Decoder.cpp is compiled but without the codec macros: it still has to
    # define vision::decode for CodecObject, and this build reports the format as
    # unsupported. On iOS the platform layer decodes and calls createImage.
    "cpp/Decoder.cpp",
    "cpp/NativeBridge.cpp",
    "cpp/ImageObject.cpp",
    "cpp/PipelineObject.cpp",
    "cpp/CodecObject.cpp",
    "cpp/NitroOnnxVision.cpp",
    "include/nitro_onnx/vision/*.hpp"
  ]
  s.exclude_files = [
    "cpp/internal/scalar_reference.*"
  ]
  s.public_header_files = "include/nitro_onnx/vision/*.hpp"
  s.header_mappings_dir = "include"

  s.requires_arc = true
  s.libraries = "c++"

  # Only the ORT-free half: vision does not link ONNX Runtime, and depending on
  # the full core would drag the runtime, CoreML and Accelerate into an app that
  # only preprocesses images.
  s.dependency "RNNitroOnnxCoreCommon"

  s.pod_target_xcconfig = {
    "CLANG_CXX_LANGUAGE_STANDARD" => "c++20",
    "CLANG_CXX_LIBRARY" => "libc++",
    "GCC_PREPROCESSOR_DEFINITIONS" => "$(inherited) NITRO_ONNX_VISION_VERSION=\"#{package['version']}\""
  }

  load 'nitrogen/generated/ios/NitroOnnxVision+autolinking.rb'
  add_nitrogen_files(s)
end
