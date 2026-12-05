require "json"

package = JSON.parse(File.read(File.join(__dir__, "package.json")))

Pod::Spec.new do |s|
  # Named after nitro.json's iosModuleName. The pod hosts the camera hybrid objects
  # and the ObjC++ bridge to the C++ scheduler; pixels and the frame contract belong
  # to NitroOnnxVision, which this pod depends on rather than recompiling.
  s.name         = "NitroOnnxVisionCamera"
  s.version      = package["version"]
  s.summary      = package["description"]
  s.license      = package["license"]
  s.authors      = package["author"] || { "Denis Cheung" => "zydbkqf@gmail.com" }
  s.homepage     = package["homepage"]
  s.source       = { :git => package["homepage"], :tag => "v#{s.version}" }
  s.platforms    = { :ios => "15.1" }
  s.static_framework = true

  # Android-only translation units stay out: cpp/android/* is JNI over ImageProxy
  # and cpp/jni/* is the Kotlin bridge, neither of which has an iOS meaning.
  s.source_files = [
    "ios/*.{h,hpp,mm,swift}",
    "cpp/*.{hpp,cpp}",
    "cpp/bridge/*.hpp",
    "cpp/pipeline/*.{hpp,cpp}",
    "include/nitro_onnx/vision_camera/*.hpp"
  ]
  s.exclude_files = [
    "cpp/android/**",
    "cpp/jni/**",
    "cpp/tests/**",
    "cpp/build*"
  ]
  s.public_header_files = [
    "include/nitro_onnx/vision_camera/*.hpp",
    "ios/CameraSchedulerBridge.h"
  ]
  s.header_mappings_dir = "."

  s.frameworks = "CoreVideo", "Foundation", "AVFoundation", "UIKit"
  s.requires_arc = true
  s.libraries = "c++"

  s.dependency "NitroModules"
  s.dependency "NitroOnnxVision"

  # The generated -Swift.h names CVPixelBufferRef, so every ObjC++ unit that imports
  # it needs CoreVideo's typedef first; Swift-only consumers are unaffected.
  s.pod_target_xcconfig = {
    "CLANG_CXX_LANGUAGE_STANDARD" => "c++20",
    "CLANG_CXX_LIBRARY" => "libc++",
    # Nitro's Swift sources import C++ headers through the clang importer; that
    # needs the ObjC++ interop mode, same as the NitroModules pod itself.
    "SWIFT_OBJC_INTEROP_MODE" => "objcxx",
    "OTHER_CPLUSPLUSFLAGS" => "$(inherited) -include CoreVideo/CoreVideo.h",
    # -I rather than HEADER_SEARCH_PATHS: CocoaPods owns that setting and drops
    # ours, and the generated specs must resolve before a sibling pod's copy.
    "OTHER_CFLAGS" =>
      "$(inherited)" \
      " -I\\\"${PODS_TARGET_SRCROOT}/include\\\"" \
      " -I\\\"${PODS_TARGET_SRCROOT}/cpp\\\"" \
      " -I\\\"${PODS_TARGET_SRCROOT}/cpp/bridge\\\"" \
      " -I\\\"${PODS_ROOT}/Headers/Public/NitroOnnxVision/include\\\"" \
      " -I\\\"${PODS_TARGET_SRCROOT}/nitrogen/generated/shared/c++\\\"" \
      " -I\\\"${PODS_TARGET_SRCROOT}/nitrogen/generated/ios\\\"",
    # Bare names first: another nitro pod can ship its own HybridCameraFrameSpec.hpp
    # and the first match wins.
    "HEADER_SEARCH_PATHS" =>
      "\"${PODS_TARGET_SRCROOT}/include\" \"${PODS_TARGET_SRCROOT}/cpp\"" \
      " \"${PODS_TARGET_SRCROOT}/cpp/bridge\"" \
      " \"${PODS_ROOT}/Headers/Public/NitroOnnxVision/include\"" \
      " \"${PODS_ROOT}/Headers/Public/NitroOnnxVision/cpp\"" \
      " \"${PODS_ROOT}/Headers/Public/NitroOnnxVision/nitrogen/generated/shared/c++\"" \
      " \"${PODS_TARGET_SRCROOT}/nitrogen/generated/shared/c++\"" \
      " \"${PODS_TARGET_SRCROOT}/nitrogen/generated/ios\"" \
      " $(inherited)",
  }

  load 'nitrogen/generated/ios/NitroOnnxVisionCamera+autolinking.rb'
  add_nitrogen_files(s)

end
