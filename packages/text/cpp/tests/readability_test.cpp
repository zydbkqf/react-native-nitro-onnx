// Golden checks for the base word splitter, the syllable rule counter and the
// frozen readability formulas (P1 §5.6).

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

#include "base/word_splitter.hpp"
#include "readability/readability_metrics.hpp"
#include "readability/syllables.hpp"

using namespace nitro::onnx::text;

namespace {

int g_failures = 0;

void check(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++g_failures;
  }
}

void checkClose(double actual, double expected, const char* what) {
  const double diff = std::fabs(actual - expected);
  const double tolerance = std::max(1e-9, std::fabs(expected) * 1e-12);
  if (diff > tolerance) {
    std::fprintf(stderr, "FAIL: %s (actual %.17g expected %.17g)\n", what, actual, expected);
    ++g_failures;
  }
}

const ReadabilityMetric& metricOf(const ReadabilityMetrics& metrics, const std::string& name) {
  for (const auto& entry : metrics) {
    if (entry.first == name) return entry.second;
  }
  static const ReadabilityMetric missing{};
  return missing;
}

void testWordSplitter() {
  {
    const auto result = splitWords("The cat sat on the mat.");
    check(result.status == WordSplitStatus::Ok, "split status");
    check(result.tokens.size() == 6, "six words before a period");
    check(result.tokens[0].text == "The" && result.tokens[0].start == 0 && result.tokens[0].end == 3,
          "first token span");
    check(result.tokens[5].text == "mat" && result.tokens[5].start == 19 &&
              result.tokens[5].end == 22,
          "last token span");
  }
  {
    const auto result = splitWords("don't well-known");
    check(result.tokens.size() == 3, "apostrophe keeps a word, hyphen splits");
    check(result.tokens[0].text == "don't", "apostrophe inside token");
    check(result.tokens[1].text == "well" && result.tokens[2].text == "known", "hyphen splits");
  }
  {
    const auto result = splitWords("'quoted' 123 Café 中文，测试");
    check(result.tokens.size() == 5, "leading/trailing apostrophe and CJK punctuation");
    check(result.tokens[0].text == "quoted", "apostrophe never starts a token");
    check(result.tokens[1].text == "123", "digits are a token");
    check(result.tokens[2].text == "Café", "accented letters keep the token");
    check(result.tokens[3].text == "中文" && result.tokens[4].text == "测试",
          "CJK separated by punctuation");
  }
  {
    const auto result = splitWords("...");
    check(result.tokens.empty(), "pure punctuation yields no token");
  }
  {
    const auto result = splitWords("bad\xFF");
    check(result.status == WordSplitStatus::InvalidUtf8, "invalid UTF-8 is reported");
  }
}

void testSyllables() {
  SyllableCounter counter;
  check(counter.count("cat") == 1, "cat");
  check(counter.count("the") == 1, "the");
  check(counter.count("happy") == 2, "happy");
  check(counter.count("table") == 2, "table");
  check(counter.count("little") == 2, "little");
  check(counter.count("rhythm") == 1, "rhythm");
  check(counter.count("123") == 0, "pure number");
  check(counter.count("don't") == 2, "apostrophe segments are counted separately");

  SyllableCounter dictionary;
  check(dictionary.loadDictionary("# word\tcount\ncat\t2\ndon't\t1\n") ==
            SyllableDictionaryStatus::Ok,
        "dictionary parses");
  check(dictionary.count("cat") == 2, "dictionary wins over rule");
  check(dictionary.count("don't") == 1, "dictionary exact token wins");
  check(dictionary.loadDictionary("cat\n") == SyllableDictionaryStatus::InvalidLine,
        "missing tab is invalid");
  check(dictionary.loadDictionary("cat\tx\n") == SyllableDictionaryStatus::InvalidCount,
        "non-numeric count is invalid");
  check(dictionary.loadDictionary("cat\t1\ncat\t2\n") ==
            SyllableDictionaryStatus::DuplicateEntry,
        "duplicate entry is invalid");
}

void testEnglishFormulas() {
  const std::string text = "The cat sat on the mat. It was happy.";
  ReadabilityCounts counts;
  counts.language = ReadabilityTextLanguage::English;
  counts.hasWords = true;
  counts.hasSyllables = true;
  counts.words = {"The", "cat", "sat", "on", "the", "mat", "It", "was", "happy"};
  counts.sentenceCount = 2;
  SyllableCounter syllables;
  const auto metrics = computeReadability(text, counts, syllables);

  check(metricOf(metrics, "characterCount").value.value() == 37, "characterCount");
  check(metricOf(metrics, "wordCount").value.value() == 9, "wordCount");
  check(metricOf(metrics, "sentenceCount").value.value() == 2, "sentenceCount");
  checkClose(metricOf(metrics, "avgSentenceLength").value.value(), 4.5, "avgSentenceLength");
  checkClose(metricOf(metrics, "avgWordLength").value.value(), 3.0, "avgWordLength");
  check(metricOf(metrics, "syllableCount").value.value() == 10, "syllableCount");
  checkClose(metricOf(metrics, "fleschReadingEase").value.value(), 108.2675, "FRE");
  checkClose(metricOf(metrics, "fleschKincaidGrade").value.value(),
             0.39 * 4.5 + 11.8 * (10.0 / 9.0) - 15.59, "FK");
  checkClose(metricOf(metrics, "colemanLiauIndex").value.value(),
             0.0588 * (37.0 / 9.0) * 100.0 - 0.296 * (2.0 / 9.0) * 100.0 - 15.8, "CLI");
  checkClose(metricOf(metrics, "automatedReadabilityIndex").value.value(),
             4.71 * (37.0 / 9.0) + 0.5 * 4.5 - 21.43, "ARI");
  check(metricOf(metrics, "wordCount").unit == "words", "wordCount unit");
  check(metricOf(metrics, "avgSentenceLength").unit == "words", "en sentence length unit");
}

void testChineseNone() {
  const std::string text = "今天天气很好。";
  ReadabilityCounts counts;
  counts.language = ReadabilityTextLanguage::Chinese;
  counts.hasWords = false;
  counts.hasSyllables = false;
  counts.sentenceCount = 1;
  SyllableCounter syllables;
  const auto metrics = computeReadability(text, counts, syllables);

  check(metricOf(metrics, "characterCount").value.value() == 7, "zh characterCount");
  check(!metricOf(metrics, "wordCount").value.has_value(), "zh none wordCount null");
  checkClose(metricOf(metrics, "avgSentenceLength").value.value(), 7.0,
             "zh sentence length by characters");
  check(metricOf(metrics, "avgSentenceLength").unit == "characters", "zh length unit");
  check(!metricOf(metrics, "avgWordLength").value.has_value(), "zh none avgWordLength null");
  check(!metricOf(metrics, "syllableCount").value.has_value(), "zh syllableCount null");
  check(!metricOf(metrics, "fleschReadingEase").value.has_value(), "zh FRE null");
  check(!metricOf(metrics, "automatedReadabilityIndex").value.has_value(), "zh ARI null");
}

void testEmptyCounts() {
  const std::string text = "!!!";
  ReadabilityCounts counts;
  counts.language = ReadabilityTextLanguage::English;
  counts.hasWords = true;
  counts.hasSyllables = true;
  counts.sentenceCount = 1;
  SyllableCounter syllables;
  const auto metrics = computeReadability(text, counts, syllables);

  check(metricOf(metrics, "characterCount").value.value() == 3, "punctuation characters");
  check(metricOf(metrics, "wordCount").value.value() == 0, "zero words is a value");
  check(metricOf(metrics, "syllableCount").value.value() == 0, "zero syllables is a value");
  check(!metricOf(metrics, "avgWordLength").value.has_value(), "W=0 avgWordLength null");
  check(!metricOf(metrics, "fleschReadingEase").value.has_value(), "W=0 FRE null");
  check(!metricOf(metrics, "fleschKincaidGrade").value.has_value(), "W=0 FK null");
  check(!metricOf(metrics, "colemanLiauIndex").value.has_value(), "W=0 CLI null");
  check(!metricOf(metrics, "automatedReadabilityIndex").value.has_value(), "W=0 ARI null");
  checkClose(metricOf(metrics, "avgSentenceLength").value.value(), 0.0, "0/1 stays a number");
}

}  // namespace

int main() {
  testWordSplitter();
  testSyllables();
  testEnglishFormulas();
  testChineseNone();
  testEmptyCounts();
  if (g_failures != 0) {
    std::fprintf(stderr, "%d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("readability_test: all checks passed\n");
  return 0;
}
