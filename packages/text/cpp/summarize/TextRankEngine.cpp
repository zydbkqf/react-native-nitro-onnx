#include "TextRankEngine.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <unordered_map>
#include <unordered_set>

#include "base/sentence_break.hpp"
#include "base/utf8_offset.hpp"

namespace nitro::onnx::text {

namespace {

// Term extraction without a real tokenizer: ASCII/Unicode letters and digits
// form words, every CJK ideograph stands alone (one char is already a term and
// keeps the similarity meaningful), everything else separates.
bool isWordByte(unsigned char b) {
  return b < 0x80 && (std::isalnum(b) != 0);
}

bool isCjkLead(unsigned char b) {
  // CJK Unified Ideographs in UTF-8 always start with 0xE4..0xE9.
  return b >= 0xE4 && b <= 0xE9;
}

size_t stepOf(unsigned char b) { return b < 0x80 ? 1 : (b < 0xE0 ? 2 : (b < 0xF0 ? 3 : 4)); }

// UTF-16 code units in a well-formed UTF-8 string: only 4-byte sequences take
// two, everything else takes one.
size_t utf16Units(std::string_view utf8) {
  size_t units = 0;
  for (size_t i = 0; i < utf8.size();) {
    const unsigned char b = static_cast<unsigned char>(utf8[i]);
    const size_t step = std::min(stepOf(b), utf8.size() - i);
    units += step == 4 ? 2 : 1;
    i += step;
  }
  return units;
}

std::vector<std::string> termsOf(std::string_view utf8) {
  std::vector<std::string> terms;
  std::string current;
  for (size_t i = 0; i < utf8.size();) {
    const unsigned char b = static_cast<unsigned char>(utf8[i]);
    const size_t step = std::min(stepOf(b), utf8.size() - i);
    if (isWordByte(b)) {
      current.push_back(static_cast<char>(std::tolower(b)));
      i += 1;
      continue;
    }
    if (isCjkLead(b) && step == 3) {
      if (!current.empty()) {
        terms.push_back(current);
        current.clear();
      }
      terms.emplace_back(utf8.substr(i, 3));
      i += 3;
      continue;
    }
    if (!current.empty()) {
      terms.push_back(current);
      current.clear();
    }
    i += step;
  }
  if (!current.empty()) terms.push_back(current);
  return terms;
}

// Classic TextRank edge weight: shared terms over the log of both sizes, so a
// long sentence does not dominate merely by being long.
double similarity(const std::unordered_set<std::string>& a, const std::unordered_set<std::string>& b) {
  size_t common = 0;
  const auto& [small, large] = a.size() <= b.size() ? std::pair{&a, &b} : std::pair{&b, &a};
  for (const auto& term : *small) {
    if (large->count(term) != 0) ++common;
  }
  if (common == 0) return 0.0;
  const double denominator = std::log(1.0 + static_cast<double>(a.size())) +
                             std::log(1.0 + static_cast<double>(b.size()));
  return denominator <= 0.0 ? 0.0 : static_cast<double>(common) / denominator;
}

}  // namespace

std::vector<RankedSentence> rankSentences(const std::string& text, const TextRankOptions& options) {
  const SentenceBreakResult split = splitSentences(text);
  if (split.status != SentenceBreakStatus::Ok || split.spans.empty()) return {};

  std::vector<std::unordered_set<std::string>> terms;
  terms.reserve(split.spans.size());
  for (const SentenceSpan& span : split.spans) {
    const std::string sentence = utf8SliceUtf16(text, span.start, span.end);
    auto raw = termsOf(sentence);
    terms.emplace_back(raw.begin(), raw.end());
  }

  const size_t n = terms.size();
  std::vector<std::unordered_map<size_t, double>> edges(n);
  for (size_t i = 0; i < n; ++i) {
    for (size_t j = i + 1; j < n; ++j) {
      const double weight = similarity(terms[i], terms[j]);
      if (weight <= 0.0) continue;
      edges[i][j] = weight;
      edges[j][i] = weight;
    }
  }

  // PageRank with a uniform teleport, 30 iterations is far past convergence for
  // the sentence counts this targets (tens, not thousands).
  constexpr size_t kIterations = 30;
  constexpr double kDamping = 0.85;
  std::vector<double> rank(n, 1.0 / static_cast<double>(n));
  std::vector<double> next(n, 0.0);
  std::vector<double> outSum(n, 0.0);
  for (size_t i = 0; i < n; ++i) {
    for (const auto& [_, weight] : edges[i]) outSum[i] += weight;
  }
  for (size_t iteration = 0; iteration < kIterations; ++iteration) {
    for (size_t i = 0; i < n; ++i) {
      double incoming = 0.0;
      for (const auto& [source, weight] : edges[i]) {
        if (outSum[source] <= 0.0) continue;
        incoming += weight / outSum[source] * rank[source];
      }
      next[i] = (1.0 - kDamping) / static_cast<double>(n) + kDamping * incoming;
    }
    rank.swap(next);
  }

  double best = 0.0;
  for (double value : rank) best = std::max(best, value);
  if (best <= 0.0) best = 1.0;

  // Rank order: score first, document position on a tie, so results are stable.
  std::vector<size_t> order(n);
  for (size_t i = 0; i < n; ++i) order[i] = i;
  std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
    if (rank[a] != rank[b]) return rank[a] > rank[b];
    return a < b;
  });

  const size_t limit = options.maxSentences == 0 ? 0 : std::min(options.maxSentences, n);

  std::vector<RankedSentence> out;
  out.reserve(limit);
  for (size_t k = 0; k < limit; ++k) {
    const size_t index = order[k];
    const SentenceSpan& span = split.spans[index];
    RankedSentence sentence;
    sentence.text = utf8SliceUtf16(text, span.start, span.end);
    sentence.score = static_cast<float>(rank[index] / best);
    sentence.start = span.start;
    sentence.end = span.end;
    out.push_back(std::move(sentence));
  }

  // Reading order, because an extractive summary is read as prose.
  std::sort(out.begin(), out.end(), [](const RankedSentence& a, const RankedSentence& b) {
    return a.start < b.start;
  });

  if (options.maxLength == 0) return out;

  // Length budget: keep document order and cut the sentence that crosses the
  // line on a code point boundary (§8.11).
  std::vector<RankedSentence> budgeted;
  size_t used = 0;
  for (auto& sentence : out) {
    const size_t length = static_cast<size_t>(sentence.end - sentence.start);
    if (used + length <= options.maxLength) {
      budgeted.push_back(sentence);
      used += length;
      continue;
    }
    const size_t remaining = options.maxLength - used;
    if (remaining == 0) break;
    // A boundary that lands between the two halves of a surrogate pair resolves
    // forwards in the slice helper, which can overshoot the budget by one unit;
    // stepping back one unit lands before the pair (§8.11).
    std::string trimmed = utf8SliceUtf16(text, sentence.start, sentence.start + static_cast<int32_t>(remaining));
    size_t trimmedUnits = utf16Units(trimmed);
    if (trimmedUnits > remaining && remaining > 1) {
      trimmed = utf8SliceUtf16(text, sentence.start, sentence.start + static_cast<int32_t>(remaining - 1));
      trimmedUnits = utf16Units(trimmed);
    }
    if (trimmed.empty() || trimmedUnits == 0) break;
    sentence.text = trimmed;
    sentence.end = sentence.start + static_cast<int32_t>(trimmedUnits);
    budgeted.push_back(std::move(sentence));
    break;
  }
  return budgeted;
}

}  // namespace nitro::onnx::text
