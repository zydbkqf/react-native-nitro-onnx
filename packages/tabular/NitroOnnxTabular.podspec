require "json"

package = JSON.parse(File.read(File.join(__dir__, "package.json")))

Pod::Spec.new do |s|
  # Named after nitro.json's iosModuleName. The pod hosts the tabular Nitro
  # module, its pure logic layer (schema/manifest/contract/binder/engine) and
  # the platform assembly leaf; core supplies the ORT Environment and session
  # facade as a separate dependency.
  s.name         = "NitroOnnxTabular"
  s.version      = package["version"]
  s.summary      = package["description"]
  s.license      = package["license"]
  s.authors      = package["author"] || { "Denis Cheung" => "zydbkqf@gmail.com" }
  s.homepage     = package["homepage"]
  s.source       = { :git => package["homepage"], :tag => "v#{s.version}" }
  s.platforms    = { :ios => "15.1" }
  s.static_framework = true

  # Production translation units only. No thirdparty sources: feature
  # preprocessing is fixed into the ONNX graph or the schema, and the digest
  # implementation is vendored under cpp/base.
  s.source_files = [
    "cpp/*.{h,hpp,cpp,mm}",
    "cpp/assets/*.{h,hpp,cpp,mm}",
    "cpp/base/*.{h,hpp,cpp,mm}",
    "cpp/engine/*.{h,hpp,cpp,mm}",
    "cpp/package/*.{h,hpp,cpp,mm}",
    "cpp/platform/*.{h,hpp,cpp,mm}",
    "cpp/schema/*.{h,hpp,cpp,mm}",
    "cpp/state/*.{h,hpp}"
  ]
  s.exclude_files = ["cpp/tests/**/*",
                     "cpp/platform/package_loader.posix.cpp",
                     "cpp/platform/package_loader.android.cpp"]

  # Tabular exposes no public C++ headers to other pods; the binding headers
  # pull in NitroModules and are kept private.
  s.public_header_files = []
  # Nitrogen's generated headers live outside `include`, so the mapping covers
  # the pod root; a narrower dir would leave them uncopied.
  s.header_mappings_dir = "."

  s.frameworks = "Foundation"
  s.requires_arc = true
  s.libraries = "c++"

  # Core brings ONNX Runtime with it; the session facade and core::Error arrive
  # from this pod, never from a second copy compiled here.
  s.dependency "RNNitroOnnxCore"

  s.pod_target_xcconfig = {
    "CLANG_CXX_LANGUAGE_STANDARD" => "c++20",
    "CLANG_CXX_LIBRARY" => "libc++",
    # Nitro's Swift sources import C++ headers through the clang importer; that
    # needs the ObjC++ interop mode, same as the NitroModules pod itself.
    "SWIFT_OBJC_INTEROP_MODE" => "objcxx",
    "OTHER_CFLAGS" =>
      "$(inherited) -I\\\"${PODS_TARGET_SRCROOT}/cpp\\\"" \
      " -I\\\"${PODS_TARGET_SRCROOT}/nitrogen/generated/shared/c++\\\"" \
      " -I\\\"${PODS_TARGET_SRCROOT}/nitrogen/generated/ios\\\"",
    "HEADER_SEARCH_PATHS" =>
      "\"${PODS_TARGET_SRCROOT}/cpp\"" \
      " \"${PODS_ROOT}/Headers/Public/NitroOnnxTabular/nitrogen/generated/shared/c++\"" \
      " \"${PODS_ROOT}/Headers/Public/NitroOnnxTabular/nitrogen/generated/ios\"" \
      " $(inherited)",
  }

  # `pod install` runs before `nitrogen` in a fresh checkout. Loading the
  # autolinking script unconditionally would make that step fail on a missing
  # generated file, so guard it the same way the other nitro pods do.
  autolinking = 'nitrogen/generated/ios/NitroOnnxTabular+autolinking.rb'
  if File.exist?(File.join(__dir__, autolinking))
    load autolinking
    add_nitrogen_files(s)
  end
end
