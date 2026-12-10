#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace nitro::onnx::text {

// Character vocabulary for punctuation restoration (P1 §3.15).
//
// Two kinds of entries coexist: positional tokens (exactly one code point, map
// one-to-one onto the model's char positions) and special tokens (`[PAD]`,
// `<unk>` …) which are multi-code-point by design and never carry a position.
enum class VocabStatus {
  Ok,
  InvalidUtf8,
  /** More than two whitespace-separated fields, or a non-numeric id. */
  InvalidLine,
  /** Explicit ids are not exactly 0 … n-1. */
  NonContiguousIds,
  /** A positional token is not a single code point, so positions would lie. */
  MultiCodePointToken,
};

struct PunctuationVocab {
  std::vector<std::string> tokens;
  /** id of each positional code point; special tokens are absent here. */
  std::unordered_map<int32_t, int32_t> positionalIds;
  int32_t padId = -1;
  int32_t unkId = -1;

  size_t size() const { return tokens.size(); }

  /** Id for a code point: the positional entry, else `[UNK]`, else -1. */
  int32_t idFor(int32_t codePoint) const;
};

struct VocabParseResult {
  VocabStatus status = VocabStatus::Ok;
  /** 1-based line number of the failure; 0 when the failure is not line-local. */
  size_t errorLine = 0;
  PunctuationVocab vocab;
};

VocabParseResult parsePunctuationVocab(std::string_view utf8);

}  // namespace nitro::onnx::text
