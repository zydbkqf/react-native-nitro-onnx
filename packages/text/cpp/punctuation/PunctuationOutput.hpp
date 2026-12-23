#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace nitro::onnx::text {

struct PunctuationEditText {
  int32_t position = 0;  // UTF-16 code units into the original text
  std::string text;
  /** Contract label id (0 none / 1 comma / 2 period / 3 question / 4 exclamation). */
  std::int32_t labelId = 0;
  /** Contract label string; empty when the engine did not fill it. */
  std::string label;
};

struct PunctuationOutput {
  std::vector<PunctuationEditText> edits;
  /** Edited text, assembled with the frozen same-position merge rule. */
  std::string text;
};

}  // namespace nitro::onnx::text
