// Keyword golden checks: single-token candidates, sentence co-occurrence graph,
// batch TF-IDF and the stopword table (P1 §5.5).

#include <cmath>
#include <cstdio>
#include <string>
#include <unordered_set>
#include <vector>

#include "keyword/KeywordEngine.hpp"
#include "keyword/Stopwords.hpp"

using namespace nitro::onnx::text;

namespace {

int g_failures = 0;

void check(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++g_failures;
  }
}

const KeywordCandidate* find(const std::vector<KeywordCandidate>& candidates,
                             const std::string& keyword) {
  for (const auto& candidate : candidates) {
    if (candidate.keyword == keyword) return &candidate;
  }
  return nullptr;
}

void testTextRank() {
  const std::string text = "alpha beta beta gamma gamma delta.";
  KeywordOptions options;
  options.topK = 10;
  const auto keywords = extractKeywords(text, options);

  check(keywords.size() == 4, "four unique terms");
  check(keywords[0].keyword == "beta", "central term with the earlier start wins the tie");
  const auto* alpha = find(keywords, "alpha");
  const auto* beta = find(keywords, "beta");
  const auto* gamma = find(keywords, "gamma");
  const auto* delta = find(keywords, "delta");
  check(alpha != nullptr && beta != nullptr && gamma != nullptr && delta != nullptr,
        "all terms reported");
  check(alpha->frequency == 1, "alpha frequency");
  check(beta->frequency == 2, "beta frequency");
  check(gamma->frequency == 2, "gamma frequency");
  check(!alpha->tfidf && !beta->tfidf, "single document is textrank");
  check(alpha->start == 0 && alpha->end == 5, "alpha span");
  check(text.substr(alpha->start, alpha->end - alpha->start) == "alpha", "span slices to keyword");
  check(beta->score <= 1.0 && beta->score > 0.0, "score is normalised");

  options.topK = 1;
  const auto one = extractKeywords(text, options);
  check(one.size() == 1 && one[0].keyword == "beta", "topK truncates after sorting");
}

void testStopwords() {
  std::unordered_set<std::string> stopwords;
  std::string table = "# comment\n\nBeta\n";
  check(parseStopwords(table, stopwords), "stopword table parses");
  check(stopwords.count("beta") == 1, "ASCII lowercased");

  KeywordOptions options;
  options.topK = 10;
  options.stopwords = &stopwords;
  const auto keywords = extractKeywords("alpha beta alpha. beta gamma.", options);
  check(find(keywords, "beta") == nullptr, "provided table replaces the builtin one");
  check(find(keywords, "alpha") != nullptr, "non-stopword kept");

  std::unordered_set<std::string> bad;
  check(!parseStopwords("bad\xFF", bad), "invalid UTF-8 is rejected");
}

void testBatchIdf() {
  std::vector<std::string> documents{"alpha alpha beta", "beta gamma"};
  KeywordOptions options;
  options.topK = 10;
  const auto batch = extractKeywordsBatch(documents, options);

  check(batch.size() == 2, "one result per document");
  check(batch[0].size() == 2 && batch[1].size() == 2, "term counts");
  check(batch[0][0].keyword == "alpha", "higher TF/IDF first");
  check(batch[0][0].tfidf && batch[1][0].tfidf, "batch source is tf-idf");
  check(batch[0][0].frequency == 2, "alpha TF");
  check(std::fabs(batch[0][0].score - 1.0) < 1e-12, "per-document best is 1.0");

  options.topK = 0;
  const auto empty = extractKeywordsBatch(documents, options);
  check(empty.size() == 2 && empty[0].empty() && empty[1].empty(), "topK 0 returns empty lists");

  const auto noDocuments = extractKeywordsBatch({}, options);
  check(noDocuments.empty(), "empty batch returns []");
}

void testCjkAndStopwords() {
  const std::string text = "今天天气很好。";
  KeywordOptions options;
  options.topK = 0;
  check(extractKeywords(text, options).empty(), "topK 0 short-circuits");

  options.topK = 10;
  const auto keywords = extractKeywords(text, options);
  check(keywords.size() == 5, "CJK ideographs split one per candidate, unique terms");
  for (const auto& keyword : keywords) {
    check(keyword.end - keyword.start == 1, "each CJK candidate is one code unit");
  }
}

}  // namespace

int main() {
  testTextRank();
  testStopwords();
  testBatchIdf();
  testCjkAndStopwords();
  if (g_failures != 0) {
    std::fprintf(stderr, "%d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("keyword_test: all checks passed\n");
  return 0;
}
