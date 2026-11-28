// Test-only stand-in for the generated TtsModelType enum. See AsrModelType.hpp.
#pragma once
namespace margelo::nitro::onnx::speech {
enum class TtsModelType {
  KOKORO = 0,
  VITS = 1,
  MATCHA = 2,
  POCKET = 3,
  ZIPVOICE = 4,
};
}
