Pod::Spec.new do |s|
  s.name         = "RNNitroOnnxSpeechIos"
  s.version      = "0.3.15"
  s.summary      = "sherpa-onnx 2.0.3 static xcframework for react-native-nitro-onnx"
  s.license      = { :type => "MIT" }
  s.authors      = { "Denis Cheung" => "zydbkqf@gmail.com" }
  s.homepage     = "https://github.com/zydbkqf/react-native-nitro-onnx"
  s.source       = { :git => "https://github.com/zydbkqf/react-native-nitro-onnx", :tag => "v#{s.version}" }
  s.platforms    = { :ios => "15.0" }

  s.vendored_frameworks = "ios/SherpaOnnxC.xcframework"
  s.static_framework    = true
  s.libraries           = "c++"
  s.frameworks          = "Accelerate"
end
