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

// One decoded code point of a token: where it starts in bytes and in UTF-16, so a
// term can be cut on a code-point boundary and still reported in the caller's
// offsets.
struct CodePoint {
  size_t byte = 0;
  size_t bytes = 0;
  int32_t utf16 = 0;
  int32_t width = 1;
  bool cjk = false;
};

std::vector<CodePoint> decodeToken(const WordToken& token) {
  std::vector<CodePoint> units;
  size_t byte = 0;
  int32_t utf16 = token.start;
  while (byte < token.text.size()) {
    utf8proc_int32_t cp = 0;
    const auto read = utf8proc_iterate(
        reinterpret_cast<const utf8proc_uint8_t*>(token.text.data() + byte),
        static_cast<utf8proc_ssize_t>(token.text.size() - byte), &cp);
    if (read < 0) break;
    const int32_t width = cp > 0xFFFF ? 2 : 1;
    units.push_back(CodePoint{byte, static_cast<size_t>(read), utf16, width, isCjkIdeograph(cp)});
    byte += static_cast<size_t>(read);
    utf16 += width;
  }
  return units;
}

// Code points, not bytes: a stopword match is counted in ideographs, and one
// ideograph outside the BMP is two UTF-16 units but still one candidate.
size_t countCodePoints(std::string_view text) {
  size_t units = 0;
  for (unsigned char c : text) {
    if ((c & 0xC0) != 0x80) ++units;
  }
  return units;
}

// The longest stopword, in code points, bounds the lookahead per position.
size_t longestStopword(const std::unordered_set<std::string>& stopwords) {
  size_t longest = 1;
  for (const auto& word : stopwords) longest = std::max(longest, countCodePoints(word));
  return longest;
}

// Splits one word-splitter token further. A CJK ideograph on its own would be a
// candidate, and that is what happens to every ideograph no stopword covers -
// but a stopword is tried first over the run, longest match first, and the span
// it covers produces no candidate at all. The packaged table carries 我们 / 但是 /
// 因为 / 为什么 alongside 的 / 是, and a per-ideograph candidate could only ever hit
// the single-ideograph half. Skipping a span rather than merging one leaves the
// remaining candidates on their own offsets, so nothing downstream shifts.
void appendTokenTerms(const WordToken& token, const std::unordered_set<std::string>& stopwords,
                      size_t maxStopwordUnits, std::vector<TermOccurrence>& terms) {
  const auto units = decodeToken(token);
  size_t i = 0;
  while (i < units.size()) {
    const bool cjk = units[i].cjk;
    size_t j = i;
    while (j < units.size() && units[j].cjk == cjk) ++j;
    if (!cjk) {
      // One candidate per non-ideograph run, as before: "don't", "2024".
      const auto& first = units[i];
      const auto& last = units[j - 1];
      terms.push_back(TermOccurrence{token.text.substr(first.byte, last.byte + last.bytes - first.byte),
                                     first.utf16, last.utf16 + last.width});
      i = j;
      continue;
    }
    size_t position = i;
    while (position < j) {
      size_t matched = 0;
      const size_t longest = std::min(maxStopwordUnits, j - position);
      for (size_t k = longest; k > 0; --k) {
        const auto& last = units[position + k - 1];
        const auto span =
            token.text.substr(units[position].byte, last.byte + last.bytes - units[position].byte);
        if (stopwords.count(span) != 0) {
          matched = k;
          break;
        }
      }
      if (matched != 0) {
        position += matched;
        continue;
      }
      const auto& unit = units[position];
      terms.push_back(TermOccurrence{token.text.substr(unit.byte, unit.bytes), unit.utf16,
                                     unit.utf16 + unit.width});
      ++position;
    }
    i = j;
  }
}

std::vector<TermOccurrence> termsOf(const std::string& text,
                                    const std::unordered_set<std::string>& stopwords) {
  const auto words = splitWords(text);
  std::vector<TermOccurrence> terms;
  if (words.status == WordSplitStatus::Ok) {
    const size_t maxStopwordUnits = longestStopword(stopwords);
    for (const auto& token : words.tokens) {
      std::vector<TermOccurrence> tokenTerms;
      appendTokenTerms(token, stopwords, maxStopwordUnits, tokenTerms);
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
