#include "keyword/KeywordEngine.hpp"

#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <utility>

#include <utf8proc.h>

#include "base/word_splitter.hpp"
#include "graph/graph_rank.hpp"

namespace nitro::onnx::text {

namespace {

struct TermOccurrence {
  std::string text;
  int32_t start = 0;
  int32_t end = 0;
};

bool isCjkIdeograph(int32_t cp) {
  return (cp >= 0x3400 && cp <= 0x4DBF) || (cp >= 0x4E00 && cp <= 0x9FFF) ||
         (cp >= 0xF900 && cp <= 0xFAFF) || (cp >= 0x20000 && cp <= 0x2FA1F);
}

bool isAsciiDigitOnly(std::string_view text) {
  if (text.empty()) return false;
  for (char c : text) {
    if (c < '0' || c > '9') return false;
  }
  return true;
}

std::string lowerAscii(std::string_view text) {
  std::string lower;
  lower.reserve(text.size());
  for (char c : text) {
    lower.push_back(c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c);
  }
  return lower;
}

// Splits one word-splitter token further: CJK ideographs become single
// candidates, everything else stays one candidate.
void appendTokenTerms(const WordToken& token, std::vector<TermOccurrence>& terms) {
  size_t byte = 0;
  int32_t utf16 = token.start;
  size_t runStart = 0;
  int32_t runUtf16Start = token.start;
  auto flushRun = [&](size_t endByte, int32_t endUtf16) {
    if (endByte > runStart) {
      terms.push_back(TermOccurrence{token.text.substr(runStart, endByte - runStart),
                                     runUtf16Start, endUtf16});
    }
  };

  while (byte < token.text.size()) {
    utf8proc_int32_t cp = 0;
    const auto read = utf8proc_iterate(
        reinterpret_cast<const utf8proc_uint8_t*>(token.text.data() + byte),
        static_cast<utf8proc_ssize_t>(token.text.size() - byte), &cp);
    if (read < 0) break;
    const int32_t width = cp > 0xFFFF ? 2 : 1;
    if (isCjkIdeograph(cp)) {
      flushRun(byte, utf16);
      terms.push_back(TermOccurrence{token.text.substr(byte, static_cast<size_t>(read)), utf16,
                                     utf16 + width});
      byte += static_cast<size_t>(read);
      utf16 += width;
      runStart = byte;
      runUtf16Start = utf16;
      continue;
    }
    byte += static_cast<size_t>(read);
    utf16 += width;
  }
  flushRun(token.text.size(), utf16);
}

std::vector<TermOccurrence> termsOf(const std::string& text,
                                    const std::unordered_set<std::string>& stopwords) {
  const auto words = splitWords(text);
  std::vector<TermOccurrence> terms;
  if (words.status == WordSplitStatus::Ok) {
    for (const auto& token : words.tokens) {
      std::vector<TermOccurrence> tokenTerms;
      appendTokenTerms(token, tokenTerms);
      for (auto& term : tokenTerms) {
        if (isAsciiDigitOnly(term.text)) continue;
        if (stopwords.count(lowerAscii(term.text)) != 0) continue;
        terms.push_back(std::move(term));
      }
    }
  }
  return terms;
}



std::vector<KeywordCandidate> rankTextRank(const std::string& text,
                                           const std::unordered_set<std::string>& stopwords,
                                           size_t topK) {
  const auto terms = termsOf(text, stopwords);
  if (terms.empty() || topK == 0) return {};

  // Group occurrences by term text, keeping the first span for the report.
  std::vector<std::string> unique;
  std::unordered_map<std::string, size_t> indexOf;
  std::vector<double> frequency;
  std::vector<KeywordCandidate> candidates;
  for (const auto& term : terms) {
    const auto [it, inserted] = indexOf.emplace(term.text, unique.size());
    if (inserted) {
      unique.push_back(term.text);
      frequency.push_back(0.0);
      candidates.push_back(KeywordCandidate{term.text, 0.0, term.start, term.end, 0.0, false});
    }
    frequency[it->second] += 1.0;
  }

  const size_t n = unique.size();
  WeightedAdjacency edges(n);
  // Window 2: adjacent occurrences are connected, repeated terms are skipped.
  // This survives lowercase prose, where UAX #29 does not break after "alpha."
  std::vector<size_t> ids(terms.size());
  for (size_t i = 0; i < terms.size(); ++i) ids[i] = indexOf.at(terms[i].text);
  for (size_t i = 0; i < ids.size(); ++i) {
    for (size_t j = i + 1; j < ids.size() && j <= i + 1; ++j) {
      if (ids[i] == ids[j]) continue;
      edges[ids[i]][ids[j]] += 1.0;
      edges[ids[j]][ids[i]] += 1.0;
    }
  }

  const auto rank = rankGraph(n, edges);
  double best = 0.0;
  for (double value : rank) best = std::max(best, value);
  if (best <= 0.0) best = 1.0;

  for (size_t i = 0; i < n; ++i) {
    candidates[i].frequency = frequency[i];
    candidates[i].score = rank[i] / best;
  }

  std::sort(candidates.begin(), candidates.end(), [](const KeywordCandidate& a,
                                                     const KeywordCandidate& b) {
    if (a.score != b.score) return a.score > b.score;
    if (a.frequency != b.frequency) return a.frequency > b.frequency;
    return a.start < b.start;
  });
  if (candidates.size() > topK) candidates.resize(topK);
  return candidates;
}

}  // namespace

std::vector<KeywordCandidate> extractKeywords(const std::string& text,
                                              const KeywordOptions& options) {
  static const std::unordered_set<std::string> kNoStopwords;
  return rankTextRank(text, options.stopwords != nullptr ? *options.stopwords : kNoStopwords,
                      options.topK);
}

std::vector<std::vector<KeywordCandidate>> extractKeywordsBatch(
    const std::vector<std::string>& documents, const KeywordOptions& options) {
  static const std::unordered_set<std::string> kNoStopwords;
  const auto& stopwords = options.stopwords != nullptr ? *options.stopwords : kNoStopwords;
  if (options.topK == 0) return std::vector<std::vector<KeywordCandidate>>(documents.size());

  std::vector<std::vector<TermOccurrence>> perDocument;
  perDocument.reserve(documents.size());
  std::unordered_map<std::string, size_t> documentFrequency;
  for (const auto& document : documents) {
    perDocument.push_back(termsOf(document, stopwords));
    std::unordered_set<std::string> seen;
    for (const auto& term : perDocument.back()) {
      if (seen.insert(term.text).second) documentFrequency[term.text] += 1;
    }
  }

  const double N = static_cast<double>(documents.size());
  std::vector<std::vector<KeywordCandidate>> result;
  result.reserve(documents.size());
  for (const auto& terms : perDocument) {
    std::vector<std::string> unique;
    std::unordered_map<std::string, size_t> indexOf;
    std::vector<double> frequency;
    std::vector<KeywordCandidate> candidates;
    for (const auto& term : terms) {
      const auto [it, inserted] = indexOf.emplace(term.text, unique.size());
      if (inserted) {
        unique.push_back(term.text);
        frequency.push_back(0.0);
        candidates.push_back(KeywordCandidate{term.text, 0.0, term.start, term.end, 0.0, true});
      }
      frequency[it->second] += 1.0;
    }
    for (size_t i = 0; i < unique.size(); ++i) {
      const double df = static_cast<double>(documentFrequency[unique[i]]);
      const double idf = std::log((N + 1.0) / (df + 1.0)) + 1.0;
      candidates[i].frequency = frequency[i];
      candidates[i].score = frequency[i] * idf;
    }
    double best = 0.0;
    for (const auto& candidate : candidates) best = std::max(best, candidate.score);
    if (best > 0.0) {
      for (auto& candidate : candidates) candidate.score /= best;
    }
    std::sort(candidates.begin(), candidates.end(), [](const KeywordCandidate& a,
                                                       const KeywordCandidate& b) {
      if (a.score != b.score) return a.score > b.score;
      if (a.frequency != b.frequency) return a.frequency > b.frequency;
      return a.start < b.start;
    });
    if (candidates.size() > options.topK) candidates.resize(options.topK);
    result.push_back(std::move(candidates));
  }
  return result;
}

}  // namespace nitro::onnx::text
