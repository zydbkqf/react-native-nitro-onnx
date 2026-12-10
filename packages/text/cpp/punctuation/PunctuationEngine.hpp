#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "jieba/jieba_adapter.hpp"
#include "model/ModelContract.hpp"
#include "model/SessionFactory.hpp"
#include "punctuation/PunctuationVocab.hpp"

namespace nitro::onnx::text {

struct PunctuationEditText {
  int32_t position = 0;  // UTF-16 code units into the original text
  std::string text;
};

struct PunctuationOutput {
  std::vector<PunctuationEditText> edits;
  /** Edited text, assembled with the frozen same-position merge rule. */
  std::string text;
};

// Char-level punctuation restoration (P1 §5.2). Owns one session; chunking, the
// vocabulary and the position mapping live here so the object layer only does
// argument checks and result wrapping.
class PunctuationEngine {
 public:
  static std::unique_ptr<PunctuationEngine> create(LoadedModelSession loaded, ModelConfig config,
                                                   PunctuationVocab vocab, size_t maxChars);

  PunctuationOutput restore(std::string_view utf8, JiebaSegmenter& jieba);

 private:
  PunctuationEngine(LoadedModelSession loaded, ModelContract contract, PunctuationVocab vocab,
                    size_t maxChars);

  /** Forward pass for one chunk; returns the argmax label per code point. */
  std::vector<int32_t> predict(std::string_view chunk, std::size_t codePoints) const;

  std::shared_ptr<::nitro_onnx::session::NativeSession> session_;
  const ModelContract contract_;
  const PunctuationVocab vocab_;
  const std::size_t maxChars_;
};

}  // namespace nitro::onnx::text
