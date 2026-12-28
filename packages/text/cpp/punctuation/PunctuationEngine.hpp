#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "jieba/jieba_adapter.hpp"
#include "model/ModelContract.hpp"
#include "model/SessionFactory.hpp"
#include "punctuation/PunctuationOutput.hpp"
#include "punctuation/PunctuationVocab.hpp"

namespace nitro::onnx::text {

// Char-level punctuation restoration (P1 §5.2). Owns one session; chunking, the
// vocabulary and the position mapping live here so the object layer only does
// argument checks and result wrapping.
class PunctuationEngine {
 public:
  static std::unique_ptr<PunctuationEngine> create(LoadedModelSession loaded, ModelConfig config,
                                                   PunctuationVocab vocab, size_t maxChars);

  PunctuationOutput restore(std::string_view utf8, JiebaSegmenter& jieba);

  // Node-level per-EP evidence; finishes profiling first (idempotent).
  std::vector<::nitro_onnx::core::ExecutionEvidence> executionEvidence() const;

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
