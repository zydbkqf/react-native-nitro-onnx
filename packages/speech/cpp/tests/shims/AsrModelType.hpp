// Test-only stand-in for nitrogen/generated/shared/c++/AsrModelType.hpp so the
// host test binary does not need the NitroModules headers. Values must match
// the generated enum order.
#pragma once
namespace margelo::nitro::onnx::speech {
enum class AsrModelType {
  WHISPER = 0,
  TRANSDUCER = 1,
  PARAFORMER = 2,
  ZIPFORMER = 3,
  CONFORMER = 4,
  WENET = 5,
  TELESPEECH = 6,
  MOONSHINE = 7,
  DOLPHIN = 8,
  NEMO = 9,
  SENSE_VOICE = 10,
};
}
