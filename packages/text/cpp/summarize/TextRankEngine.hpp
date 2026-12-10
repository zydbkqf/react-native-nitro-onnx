#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace nitro::onnx::text {

// One extracted sentence (§8.5). `start` / `end` are UTF-16 code units against
// the input, so `text` is exactly `input.slice(start, end)`.
struct RankedSentence {
  std::string text;
  float score = 0;
  std::int32_t start = 0;
  std::int32_t end = 0;
};

struct TextRankOptions {
  size_t maxSentences = 3;
  // 0 means "no length budget"; counted in UTF-16 code units.
  size_t maxLength = 0;
};

// TextRank over sentence-to-sentence term overlap (§8.5, §8.11). Extractive and
// dependency-free: no tokenizer, no dictionary, so the result only depends on
// the input and the options.
//
// `scores` are normalised so the best sentence is 1.0, and the returned order
// is always document order; ties in the ranking break by position. When the
// length budget runs out the last kept sentence is truncated on a code point
// boundary rather than dropping a surrogate pair.
std::vector<RankedSentence> rankSentences(const std::string& text, const TextRankOptions& options);

}  // namespace nitro::onnx::text
