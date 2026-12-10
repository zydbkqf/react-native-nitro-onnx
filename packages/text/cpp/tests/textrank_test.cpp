// TextRank ranking and span rules (§8.5, §8.11). Pure compute: only the
// sentence splitter and the UTF-16 helpers are involved.
//
// Build:  cmake -S packages/text -B /tmp/text-build -DNITRO_ONNX_TEXT_BUILD_TESTS=ON
// Run:    /tmp/text-build/textrank_test

#include <cstdio>
#include <string>
#include <vector>

#include "summarize/TextRankEngine.hpp"

using namespace nitro::onnx::text;

namespace {

int g_failures = 0;

void check(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL %s\n", what);
    ++g_failures;
  }
}

TextRankOptions options(size_t maxSentences, size_t maxLength = 0) {
  TextRankOptions o;
  o.maxSentences = maxSentences;
  o.maxLength = maxLength;
  return o;
}

void testOrderingAndScores() {
  const std::string text = "The cat sat on the mat. Rain fell in the city. The cat sat on the mat. Cats like mats.";
  const auto ranked = rankSentences(text, options(3));
  check(ranked.size() == 3, "three sentences keep three");
  // Document order, whatever the ranking order was.
  for (size_t i = 1; i < ranked.size(); ++i) {
    check(ranked[i - 1].start < ranked[i].start, "output is in document order");
  }
  float best = 0.0f;
  for (const auto& sentence : ranked) {
    check(sentence.text == text.substr(static_cast<size_t>(sentence.start), sentence.text.size()),
          "text matches the span");
    best = std::max(best, sentence.score);
    check(sentence.score > 0.0f && sentence.score <= 1.0f, "score stays in (0, 1]");
  }
  check(best == 1.0f, "the best sentence is normalised to 1");
  // The repeated sentence is the most central one, so it must be in the result.
  bool repeated = false;
  for (const auto& sentence : ranked) repeated = repeated || sentence.text == "The cat sat on the mat.";
  check(repeated, "the repeated sentence is selected");
}

void testTiesAreStable() {
  // Capital after the terminator, otherwise UAX#29 SB8 keeps it one sentence.
  const std::string text = "Aa bb cc. Aa bb cc. Aa bb cc.";
  const auto ranked = rankSentences(text, options(2));
  check(ranked.size() == 2, "ties: two sentences");
  check(ranked[0].score == ranked[1].score, "ties keep equal scores");
  check(ranked[0].start < ranked[1].start, "ties keep document order");
}

void testBudget() {
  const std::string text = "First sentence here. Second one is longer here. Third one.";
  const auto ranked = rankSentences(text, options(3, 22));
  check(!ranked.empty(), "budget: at least one sentence");
  size_t total = 0;
  for (const auto& sentence : ranked) total += static_cast<size_t>(sentence.end - sentence.start);
  check(total <= 22, "budget is respected");

  // Cutting inside a surrogate pair must snap to the code point (§8.11).
  const std::string emoji = "a😀b. C.";
  const auto exact = rankSentences(emoji, options(1, 3));
  check(exact.size() == 1, "budget: one sentence");
  check(exact[0].text == std::string("a\xF0\x9F\x98\x80") && exact[0].end - exact[0].start == 3,
        "budget stops on a code point boundary");
  const auto shortened = rankSentences(emoji, options(1, 2));
  check(shortened[0].text == "a" && shortened[0].end - shortened[0].start == 1,
        "budget snaps back instead of splitting the pair");
}

void testChinese() {
  const std::string text = "我爱北京天安门。北京很美。今天天气不错。";
  const auto ranked = rankSentences(text, options(2));
  check(ranked.size() == 2, "chinese: two sentences");
  float best = 0.0f;
  for (const auto& sentence : ranked) best = std::max(best, sentence.score);
  check(best == 1.0f, "chinese: normalised best is 1");
  bool sharesTopic = false;
  for (const auto& sentence : ranked) sharesTopic = sharesTopic || sentence.text.find("北京") != std::string::npos;
  check(sharesTopic, "chinese: the 北京 sentences rank high");
}

void testDegenerate() {
  check(rankSentences("", options(3)).empty(), "empty text yields nothing");
  check(rankSentences("   ", options(3)).empty(), "whitespace yields nothing");
  check(rankSentences("Just one sentence.", options(3)).size() == 1, "one sentence is returned once");
  check(rankSentences("Just one sentence.", options(0)).empty(), "maxSentences 0 yields nothing");
}

}  // namespace

int main() {
  testOrderingAndScores();
  testTiesAreStable();
  testBudget();
  testChinese();
  testDegenerate();
  if (g_failures != 0) {
    std::fprintf(stderr, "%d check(s) failed\n", g_failures);
    return 1;
  }
  std::printf("textrank_test ok\n");
  return 0;
}
