// Keyword golden checks: single-token candidates, sentence co-occurrence graph,
// batch TF-IDF and the stopword table (P1 §5.5).

#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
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


// The file that ships. Merging it into builtinStopwords() happens in the Nitro
// layer, where the bundle is visible, so what this test can still own is the
// artifact itself: it must parse, stay UTF-8, and keep both the single-ideograph
// and the multi-character halves that keyword extraction depends on.
// parseStopwords() clears its output set, which is what makes the packaged table
// replace a caller's table instead of extending it. The merge site in
// NitroTextKeywordExtractor.cpp depends on knowing this: handing it the builtin
// set would silently delete every English function word. Asserted here so the
// next person does not have to rediscover it from a device probe.
void testParseStopwordsReplaces() {
  std::unordered_set<std::string> out{"sentinel"};
  check(parseStopwords("的\n是\n", out), "a two-line table parses");
  check(out.size() == 2, "the parsed set has exactly the file's terms");
  check(out.count("sentinel") == 0, "the output set is replaced, not extended");
  check(builtinStopwords().count("the") == 1, "the builtin table still carries English");
}

void testPackagedZhStopwords() {
  const std::string path = std::string(NITRO_ONNX_TEXT_TEXT_ROOT) + "/dict/zh/stopwords.txt";
  std::ifstream input(path, std::ios::binary);
  check(input.good(), "dict/zh/stopwords.txt is readable");
  if (!input.good()) return;
  std::ostringstream buffer;
  buffer << input.rdbuf();
  const std::string bytes = buffer.str();

  check(bytes.size() > 3 && bytes.compare(0, 3, "\xEF\xBB\xBF") != 0,
        "the file has no UTF-8 BOM, which parseStopwords would read as a term prefix");

  std::unordered_set<std::string> terms;
  size_t errorByte = 0;
  check(parseStopwords(bytes, terms, &errorByte), "the packaged table parses as UTF-8");
  if (!terms.empty()) {
    check(terms.size() > 150 && terms.size() < 300, "the table stays in the reviewed size range");
    check(terms.count("的") == 1, "single-ideograph particles are present");
    check(terms.count("我们") == 1, "multi-character pronouns are present");
    check(terms.count("但是") == 1, "contrastive conjunctions are present");
    // The rule from LICENSE-DATA, checked rather than trusted: a content word in
    // this file silently removes a real keyword from every ranking.
    check(terms.count("用户") == 0, "content nouns are not in the table");
    check(terms.count("研究") == 0, "content nouns are not in the table");
    check(terms.count("发展") == 0, "content nouns are not in the table");
    for (const auto& term : terms) {
      check(!term.empty(), "no empty term");
    }
  }

  // Comments and blank lines are structure, not terms.
  check(terms.count("#") == 0, "comment markers never become terms");
}

// A stopword covering several ideographs removes the whole span, and the
// candidates around it keep their own UTF-16 offsets. That second half is the
// point: extraction reports offsets into the original text, so a removed span
// must not shift its neighbours.
void testCjkStopwordSpans() {
  std::unordered_set<std::string> spans;
  check(parseStopwords("我们\n但是\n", spans), "span table parses");
  KeywordOptions options;
  options.topK = 10;
  options.stopwords = &spans;

  // 我0 们1 研2 究3 但4 是5 发6 展7
  const std::string text = "我们研究但是发展";
  const auto keywords = extractKeywords(text, options);
  check(keywords.size() == 4, "two two-ideograph spans remove four ideographs");
  for (const char* gone : {"我", "们", "但", "是"}) {
    check(find(keywords, gone) == nullptr, "both ideographs of a span are gone");
  }
  const auto* yan = find(keywords, "研");
  const auto* jiu = find(keywords, "究");
  const auto* fa = find(keywords, "发");
  const auto* zhan = find(keywords, "展");
  check(yan != nullptr && yan->start == 2 && yan->end == 3, "the ideograph after a span keeps its offset");
  check(jiu != nullptr && jiu->start == 3 && jiu->end == 4, "and its neighbour");
  check(fa != nullptr && fa->start == 6 && fa->end == 7, "the ideograph after two spans");
  check(zhan != nullptr && zhan->start == 7 && zhan->end == 8, "and its neighbour");

  // Longest match first: 因为 wins over 为, so neither ideograph becomes a term.
  std::unordered_set<std::string> overlapping;
  check(parseStopwords("因为\n为\n", overlapping), "overlapping table parses");
  options.stopwords = &overlapping;
  check(extractKeywords("因为", options).empty(), "the longest entry wins over its suffix");
  const auto single = extractKeywords("认为", options);
  check(single.size() == 1 && single[0].keyword == "认",
        "a single-ideograph entry still filters on its own");

  // A span never covers punctuation, and an ASCII table leaves CJK alone.
  std::unordered_set<std::string> english;
  check(parseStopwords("the\n", english), "ASCII table parses");
  options.stopwords = &english;
  check(extractKeywords("我们研究", options).size() == 4, "an English stopword does not touch CJK");
}

// The packaged table, merged the way the Nitro layer merges it: without the
// builtin half, English function words stop being filtered on a device that has
// the bundle. This is the test the earlier one was missing - it asserted that
// 我们 was in the file, not that it filtered anything.
void testPackagedZhStopwordsFilter() {
  const std::string path = std::string(NITRO_ONNX_TEXT_TEXT_ROOT) + "/dict/zh/stopwords.txt";
  std::ifstream input(path, std::ios::binary);
  check(input.good(), "packaged table is readable for the extraction test");
  if (!input.good()) return;
  std::ostringstream buffer;
  buffer << input.rdbuf();

  std::unordered_set<std::string> parsed;
  check(parseStopwords(buffer.str(), parsed), "packaged table parses");
  std::unordered_set<std::string> merged = builtinStopwords();
  merged.insert(parsed.begin(), parsed.end());

  KeywordOptions options;
  options.topK = 10;
  options.stopwords = &merged;
  const auto keywords = extractKeywords("我们今天研究天气，但是我们不知道结果。", options);
  for (const char* gone : {"我", "们", "但", "是"}) {
    check(find(keywords, gone) == nullptr, "a packaged multi-ideograph entry filters its ideographs");
  }
  check(find(keywords, "研") != nullptr, "a content ideograph survives the packaged table");
  check(find(keywords, "究") != nullptr, "a content ideograph survives the packaged table");
  const auto english = extractKeywords("the weather forecast", options);
  check(find(english, "the") == nullptr && find(english, "weather") != nullptr,
        "the merged table still filters English function words");
}

}  // namespace

int main() {
  testTextRank();
  testStopwords();
  testBatchIdf();
  testCjkAndStopwords();
  testParseStopwordsReplaces();
  testPackagedZhStopwords();
  testCjkStopwordSpans();
  testPackagedZhStopwordsFilter();
  if (g_failures != 0) {
    std::fprintf(stderr, "%d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("keyword_test: all checks passed\n");
  return 0;
}
