#include "readability/readability_metrics.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

#include <utf8proc.h>

namespace nitro::onnx::text {

namespace {

ReadabilityMetric makeMetric(std::optional<double> value, const char* unit) {
  if (value.has_value() && *value == 0.0) *value = 0.0;  // normalise -0 to +0
  return ReadabilityMetric{value, unit};
}

std::optional<double> ratio(double numerator, double denominator) {
  if (denominator == 0.0 || !std::isfinite(denominator) || !std::isfinite(numerator)) {
    return std::nullopt;
  }
  return numerator / denominator;
}

int64_t codePointLength(std::string_view utf8) {
  int64_t count = 0;
  size_t byte = 0;
  while (byte < utf8.size()) {
    utf8proc_int32_t cp = 0;
    const auto read = utf8proc_iterate(
        reinterpret_cast<const utf8proc_uint8_t*>(utf8.data() + byte),
        static_cast<utf8proc_ssize_t>(utf8.size() - byte), &cp);
    if (read < 0) break;
    byte += static_cast<size_t>(read);
    ++count;
  }
  return count;
}

}  // namespace

// Frozen golden contract: this counts every code point except LF/CR (spaces and
// punctuation included), not only letters. The readability golden values in
// readability_test.cpp (English 37, zh 7, punctuation-only 3) are bound to this
// exact count. Changing to the standard letter-only definition is a product
// behavior change; if it ever happens, recompute those golden values in the
// same pass.
int64_t countCharacters(std::string_view utf8) {
  int64_t count = 0;
  size_t byte = 0;
  while (byte < utf8.size()) {
    utf8proc_int32_t cp = 0;
    const auto read = utf8proc_iterate(
        reinterpret_cast<const utf8proc_uint8_t*>(utf8.data() + byte),
        static_cast<utf8proc_ssize_t>(utf8.size() - byte), &cp);
    if (read < 0) break;
    byte += static_cast<size_t>(read);
    if (cp == 0x000A || cp == 0x000D) continue;
    ++count;
  }
  return count;
}

ReadabilityMetrics computeReadability(std::string_view utf8, const ReadabilityCounts& counts,
                                      const SyllableCounter& syllables) {
  const double C = static_cast<double>(countCharacters(utf8));
  const double S = static_cast<double>(counts.sentenceCount);
  const bool english = counts.language == ReadabilityTextLanguage::English;
  const bool hasWords = counts.hasWords;

  double W = 0.0;
  double Y = 0.0;
  int64_t wordCodePoints = 0;
  if (hasWords) {
    W = static_cast<double>(counts.words.size());
    for (const auto& word : counts.words) wordCodePoints += codePointLength(word);
    if (english && counts.hasSyllables) {
      for (const auto& word : counts.words) Y += syllables.count(word);
    }
  }

  ReadabilityMetrics metrics;
  metrics.emplace_back("characterCount", makeMetric(static_cast<double>(C), "characters"));
  metrics.emplace_back("wordCount", makeMetric(hasWords ? std::optional<double>(W) : std::nullopt, "words"));
  metrics.emplace_back("sentenceCount", makeMetric(S, "sentences"));

  std::optional<double> avgSentenceLength;
  if (hasWords) {
    avgSentenceLength = english ? ratio(W, S) : ratio(C, S);
  } else if (english) {
    avgSentenceLength = ratio(W, S);
  } else {
    // zh `none`: no word boundaries, sentence length stays a character ratio.
    avgSentenceLength = ratio(C, S);
  }
  metrics.emplace_back("avgSentenceLength",
                       makeMetric(avgSentenceLength, english ? "words" : "characters"));

  const std::optional<double> avgWordLength =
      hasWords ? ratio(static_cast<double>(wordCodePoints), W) : std::nullopt;
  metrics.emplace_back("avgWordLength", makeMetric(avgWordLength, "characters"));

  const std::optional<double> syllableCount =
      (english && counts.hasSyllables) ? std::optional<double>(Y) : std::nullopt;
  metrics.emplace_back("syllableCount", makeMetric(syllableCount, "syllables"));

  const bool formulas = english && hasWords && W > 0.0 && S > 0.0 && counts.hasSyllables;
  if (formulas) {
    const double WdivS = W / S;
    const double YdivW = Y / W;
    const double CdivW = C / W;
    const double SdivW = S / W;
    metrics.emplace_back("fleschReadingEase",
                         makeMetric(206.835 - 1.015 * WdivS - 84.6 * YdivW, "score"));
    metrics.emplace_back("fleschKincaidGrade",
                         makeMetric(0.39 * WdivS + 11.8 * YdivW - 15.59, "grade"));
    metrics.emplace_back("colemanLiauIndex",
                         makeMetric(0.0588 * CdivW * 100.0 - 0.296 * SdivW * 100.0 - 15.8, "grade"));
    metrics.emplace_back("automatedReadabilityIndex",
                         makeMetric(4.71 * CdivW + 0.5 * WdivS - 21.43, "grade"));
  } else {
    metrics.emplace_back("fleschReadingEase", makeMetric(std::nullopt, "score"));
    metrics.emplace_back("fleschKincaidGrade", makeMetric(std::nullopt, "grade"));
    metrics.emplace_back("colemanLiauIndex", makeMetric(std::nullopt, "grade"));
    metrics.emplace_back("automatedReadabilityIndex", makeMetric(std::nullopt, "grade"));
  }

  return metrics;
}

}  // namespace nitro::onnx::text
