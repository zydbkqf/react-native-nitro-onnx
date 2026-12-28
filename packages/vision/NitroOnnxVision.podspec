require "json"

package = JSON.parse(File.read(File.join(__dir__, "package.json")))

Pod::Spec.new do |s|
  # Named after nitro.json's iosModuleName. The pod hosts the vision Nitro module,
  # its native integration driver and the ORT-free model layer, because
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
  s.platforms    = { :ios => "15.1" }
  s.static_framework = true

  # Production translation units only, listed one by one: `cpp/tests`, `cpp/bench`
  # and `cpp/internal/scalar_reference.cpp` (the correctness oracle) carry their
  # own main() or must never ship. `thirdparty` is built by CMake only; on iOS
  # pixels arrive already decoded by the platform layer.
  s.source_files = [
    "cpp/*.{h,hpp}",
    "cpp/internal/*.{h,hpp}",
    "cpp/integration/*.{h,hpp}",
    "cpp/models/*.{h,hpp}",
    "cpp/Error.cpp",
    "cpp/ImageBuffer.cpp",
    "cpp/ImageGeometry.cpp",
    "cpp/FrameInfo.cpp",
    "cpp/PixelFormat.cpp",
    "cpp/PreprocessPlan.cpp",
    "cpp/TensorBuffer.cpp",
    "cpp/Warp.cpp",
    # The frame lease contract: FrameLeaseSource and the YUV mapping are what
    # camera adapters hand pixels through, so they ship with Vision.
    "cpp/frame_source.cpp",
    "cpp/YuvLayout.cpp",
    "cpp/internal/allocation_probe.cpp",
    "cpp/internal/fused_kernel.cpp",
    "cpp/internal/resample.cpp",
    "cpp/internal/yuv.cpp",
    "cpp/internal/yuv_color.cpp",
    "cpp/NativeAccess.cpp",
    # Stage handles: weak-only registry, no Nitro types, so it belongs to the
    # pixel library rather than to the binding layer.
    "cpp/PipelineStage.cpp",
    # Decoder.cpp compiles without the codec macros: it still defines
    # vision::decode for CodecObject and reports the format as unsupported.
    "cpp/Decoder.cpp",
    "cpp/NativeBridge.cpp",
    "cpp/DetectorObject.cpp",
    "cpp/QuadObject.cpp",
    "cpp/SegmenterObject.cpp",
    "cpp/OcrObject.cpp",
    "cpp/ImageEmbedderObject.cpp",
    "cpp/FaceRecognizerObject.cpp",
    "cpp/EmbeddingEngine.cpp",
    "cpp/FaceAlign.cpp",
    "cpp/VisionDecode.cpp",
    # Platform decoder: ImageIO handles everything the pod does not vendor,
    # including HEIC and, on iOS 14+, WebP.
    "cpp/platform/PlatformDecode.ios.mm",
    "cpp/platform/vision_resource.ios.mm",
    "cpp/ImageObject.cpp",
    "cpp/PipelineObject.cpp",
    "cpp/CodecObject.cpp",
    "cpp/NitroOnnxVision.cpp",
    # Session: core::Session behind a Nitro object.
    # Integration: the one place that sees pixels and a session at once.
    "cpp/integration/ImageInput.cpp",
    "cpp/integration/RunOnImage.cpp",
    "cpp/integration/NativeRunOnImage.cpp",
    "cpp/integration/NativeDetect.cpp",
    # Stage protocol: the one integration file that reads and writes context
    # values, so it is the one that needs Nitro's AnyMap headers.
    "cpp/integration/DetectorStage.cpp",
    # OCR stage: reads the detector's boxes, writes text.
    "cpp/integration/OcrStage.cpp",
    "cpp/integration/SegmenterStage.cpp",
    "cpp/integration/OverlayDescribe.cpp",
    "cpp/integration/FaceStage.cpp",
    "cpp/integration/EmbedderStage.cpp",
    # Model task layer: ORT-free, compiles on its own.
    "cpp/models/Error.cpp",
    "cpp/models/ModelPreprocess.cpp",
    "cpp/models/Classification.cpp",
    "cpp/models/Detection.cpp",
    "cpp/models/DbDetection.cpp",
    "cpp/models/Recognition.cpp",
    "cpp/models/Document.cpp",
    "cpp/models/BlazeFace.cpp",
    "cpp/models/MoveNet.cpp",
    "cpp/models/Segmentation.cpp",
    "include/nitro_onnx/vision/*.hpp",
    "include/nitro_onnx/integration/*.hpp",
    "include/nitro_onnx/models/*.hpp"
  ]
  s.exclude_files = [
    "cpp/internal/scalar_reference.*",
    # One platform decoder per platform: the pod is iOS-only, so the host stub
    # and the Android implementation must not be linked in.
    "cpp/platform/PlatformDecode.none.cpp",
    "cpp/platform/PlatformDecode.android.cpp",
    "cpp/platform/vision_resource.none.cpp",
    "cpp/platform/vision_resource.android.cpp"
  ]
  s.public_header_files = [
    "include/nitro_onnx/vision/*.hpp",
    "include/nitro_onnx/integration/*.hpp",
    "include/nitro_onnx/models/*.hpp"
  ]
  # Nitrogen's generated headers live outside `include`, so the mapping has to
  # cover the pod root: a narrower dir leaves them uncopied while the generated
  # umbrella still imports them by relative path. Consumers therefore see
  # `include/nitro_onnx/...`; our own sources get the plain include dir below.
  s.header_mappings_dir = "."

  s.frameworks = "ImageIO", "CoreGraphics", "Foundation"
  s.requires_arc = true
  s.libraries = "c++"

  # Core brings ONNX Runtime and CoreML with it; its CMake target keeps the ORT-free
  # half. The dependency closure grew when the package absorbed the inference
  # layers — an image-only app now links a runtime it does not call. The ORT-free
  # target itself did not grow: it is still nitro_onnx_vision + core_common, and
  # NITRO_ONNX_VISION_WITH_INFERENCE=OFF builds exactly that.
  s.dependency "RNNitroOnnxCore"

  s.pod_target_xcconfig = {
    "CLANG_CXX_LANGUAGE_STANDARD" => "c++20",
    "CLANG_CXX_LIBRARY" => "libc++",
    # Nitro's Swift sources import C++ headers through the clang importer; that
    # needs the ObjC++ interop mode, same as the NitroModules pod itself.
    "SWIFT_OBJC_INTEROP_MODE" => "objcxx",
    "GCC_PREPROCESSOR_DEFINITIONS" =>
      "$(inherited) NITRO_ONNX_INTEGRATION_BUILD=1 NITRO_ONNX_MODELS_BUILD=1 " \
      "NITRO_ONNX_INTEGRATION_HAVE_ANYMAP=1",
    # xcconfig strips plain quotes from macros, so version strings have to travel
    # as an escaped C literal; in GCC_PREPROCESSOR_DEFINITIONS the compiler would
    # see 0.3.16 and reject it as a floating constant suffix.
    # -I rather than HEADER_SEARCH_PATHS: CocoaPods owns that setting and drops
    # ours, and the generated specs have to resolve before a sibling pod's copy.
    "OTHER_CFLAGS" =>
      "$(inherited) -DNITRO_ONNX_VISION_VERSION=\\\"#{package['version']}\\\"" \
      " -DNITRO_ONNX_INTEGRATION_VERSION=\\\"#{package['version']}\\\"" \
      " -I\\\"${PODS_TARGET_SRCROOT}/include\\\"" \
      " -I\\\"${PODS_TARGET_SRCROOT}/cpp\\\"" \
      " -I\\\"${PODS_TARGET_SRCROOT}/nitrogen/generated/shared/c++\\\"" \
      " -I\\\"${PODS_TARGET_SRCROOT}/nitrogen/generated/ios\\\"",
    # Our sources include "nitro_onnx/..." relative to `include`, and the generated
    # bridge includes its sibling specs by bare file name. Those bare names must be
    # searched before `$(inherited)`: another nitro pod in the app can ship its own
    # HybridImageSpec.hpp, and the first match wins.
    "HEADER_SEARCH_PATHS" =>
      "\"${PODS_TARGET_SRCROOT}/include\" \"${PODS_TARGET_SRCROOT}/cpp\"" \
      " \"${PODS_ROOT}/Headers/Public/NitroOnnxVision/nitrogen/generated/shared/c++\"" \
      " \"${PODS_ROOT}/Headers/Public/NitroOnnxVision/nitrogen/generated/ios\"" \
      " $(inherited)",
  }

  load 'nitrogen/generated/ios/NitroOnnxVision+autolinking.rb'
  add_nitrogen_files(s)

end
