require "json"

package = JSON.parse(File.read(File.join(__dir__, "package.json")))

Pod::Spec.new do |s|
  # Named after nitro.json's iosModuleName. One pod hosts three Nitro modules
  # (vision, session, integration) and the ORT-free model layer, because
  # installing one package is meant to be enough: an app that only preprocesses
  # images pays for the same pod, but the C++ targets inside still separate the
  # ORT-free layer from the inference one.
  s.name         = "NitroOnnxVision"
  s.version      = package["version"]
  s.summary      = package["description"]
  s.license      = package["license"]
  s.authors      = package["author"] || { "Denis Cheung" => "zydbkqf@gmail.com" }
  s.homepage     = package["homepage"]
  s.source       = { :git => package["homepage"], :tag => "v#{s.version}" }
  s.platforms    = { :ios => "15.0" }
  s.static_framework = true

  # Production translation units only, listed one by one: `cpp/tests`, `cpp/bench`
  # and `cpp/internal/scalar_reference.cpp` (the correctness oracle) carry their
  # own main() or must never ship. `thirdparty` is built by CMake only; on iOS
  # pixels arrive already decoded by the platform layer.
  s.source_files = [
    "cpp/*.{h,hpp}",
    "cpp/internal/*.{h,hpp}",
    "cpp/session/*.{h,hpp}",
    "cpp/integration/*.{h,hpp}",
    "cpp/models/*.{h,hpp}",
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
    # Decoder.cpp compiles without the codec macros: it still defines
    # vision::decode for CodecObject and reports the format as unsupported.
    "cpp/Decoder.cpp",
    "cpp/NativeBridge.cpp",
    "cpp/ImageObject.cpp",
    "cpp/PipelineObject.cpp",
    "cpp/CodecObject.cpp",
    "cpp/NitroOnnxVision.cpp",
    # Session: core::Session behind a Nitro object.
    "cpp/session/CoreBackedSession.cpp",
    "cpp/session/SessionObject.cpp",
    "cpp/session/NativeSession.cpp",
    "cpp/session/NitroOnnxSession.cpp",
    # Integration: the one place that sees pixels and a session at once.
    "cpp/integration/ImageInput.cpp",
    "cpp/integration/RunOnImage.cpp",
    "cpp/integration/NativeRunOnImage.cpp",
    "cpp/integration/NativeDetect.cpp",
    "cpp/integration/NitroOnnxIntegration.cpp",
    # Model task layer: ORT-free, compiles on its own.
    "cpp/models/Error.cpp",
    "cpp/models/ModelPreprocess.cpp",
    "cpp/models/Classification.cpp",
    "cpp/models/Detection.cpp",
    "include/nitro_onnx/vision/*.hpp",
    "include/nitro_onnx/session/*.hpp",
    "include/nitro_onnx/integration/*.hpp",
    "include/nitro_onnx/models/*.hpp"
  ]
  s.exclude_files = [
    "cpp/internal/scalar_reference.*"
  ]
  s.public_header_files = [
    "include/nitro_onnx/vision/*.hpp",
    "include/nitro_onnx/session/*.hpp",
    "include/nitro_onnx/integration/*.hpp",
    "include/nitro_onnx/models/*.hpp"
  ]
  s.header_mappings_dir = "include"

  s.requires_arc = true
  s.libraries = "c++"

  # Core brings ONNX Runtime and CoreML with it; core-common is the ORT-free
  # half. The dependency closure grew when the package absorbed the inference
  # layers — an image-only app now links a runtime it does not call. The ORT-free
  # target itself did not grow: it is still nitro_onnx_vision + core_common, and
  # NITRO_ONNX_VISION_WITH_INFERENCE=OFF builds exactly that.
  s.dependency "RNNitroOnnxCoreCommon"
  s.dependency "RNNitroOnnxCore"

  s.pod_target_xcconfig = {
    "CLANG_CXX_LANGUAGE_STANDARD" => "c++20",
    "CLANG_CXX_LIBRARY" => "libc++",
    "GCC_PREPROCESSOR_DEFINITIONS" =>
      "$(inherited) NITRO_ONNX_VISION_VERSION=\"#{package['version']}\"" \
      " NITRO_ONNX_SESSION_BUILD=1 NITRO_ONNX_SESSION_VERSION=\"#{package['version']}\"" \
      " NITRO_ONNX_INTEGRATION_BUILD=1 NITRO_ONNX_INTEGRATION_VERSION=\"#{package['version']}\"" \
      " NITRO_ONNX_MODELS_BUILD=1"
  }

  load 'nitrogen/generated/ios/NitroOnnxVision+autolinking.rb'
  add_nitrogen_files(s)
end
