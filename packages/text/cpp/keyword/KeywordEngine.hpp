#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace nitro::onnx::text {

struct KeywordCandidate {
  std::string keyword;
  double score = 0;
  int32_t start = 0;
  int32_t end = 0;
  double frequency = 0;
  bool tfidf = false;
};

struct KeywordOptions {
  size_t topK = 10;
  const std::unordered_set<std::string>* stopwords = nullptr;
};

// P1 §5.5 v1: candidates are single word-splitter tokens (CJK ideographs are
// split one per candidate, except that a stopword covering several ideographs
// removes the whole span), stopwords are matched case-insensitively, and the
// graph connects two terms when they occur in the same sentence.
std::vector<KeywordCandidate> extractKeywords(const std::string& text,
                                              const KeywordOptions& options);

// Batch TF-IDF. IDF is computed only over this call's documents; each document
// is sorted and truncated independently, scores normalised to its own best.
std::vector<std::vector<KeywordCandidate>> extractKeywordsBatch(
    const std::vector<std::string>& documents, const KeywordOptions& options);

}  // namespace nitro::onnx::text
