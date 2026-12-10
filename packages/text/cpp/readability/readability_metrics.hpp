#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "readability/syllables.hpp"

namespace nitro::onnx::text {

// One reported metric (P1 §3.8). `value` is absent only when the metric is not
// applicable for the language or the chosen segmentation mode.
struct ReadabilityMetric {
  std::optional<double> value;
  std::string unit;
};

using ReadabilityMetrics = std::vector<std::pair<std::string, ReadabilityMetric>>;

enum class ReadabilityTextLanguage { English, Chinese };

struct ReadabilityCounts {
  ReadabilityTextLanguage language = ReadabilityTextLanguage::English;
  // Word tokens in source order; empty when the mode has no word boundaries.
  std::vector<std::string> words;
  bool hasWords = false;
  // English only; Chinese reports null for every syllable / formula metric.
  bool hasSyllables = false;
  int32_t sentenceCount = 0;
};

// Counts code points that are not a line break (P1 §5.6).
int64_t countCharacters(std::string_view utf8);

// Applies the frozen formulas with one shared set of counts. Never returns NaN,
// Inf or -0.
ReadabilityMetrics computeReadability(std::string_view utf8, const ReadabilityCounts& counts,
                                      const SyllableCounter& syllables);

}  // namespace nitro::onnx::text
