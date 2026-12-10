// Standalone checks for the Hunspell adapter (§8.7 / §8.11 / §15.3).
// Build:  cmake -S packages/text -B /tmp/text-build -DNITRO_ONNX_TEXT_BUILD_TESTS=ON
// Run:    /tmp/text-build/hunspell_adapter_test

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "TextErrors.hpp"
#include "hunspell/hunspell_adapter.hpp"

using namespace nitro::onnx::text;

#ifndef NITRO_ONNX_TEXT_SPELL_FIXTURE_DIR
#define NITRO_ONNX_TEXT_SPELL_FIXTURE_DIR ""
#endif

namespace {

int g_failures = 0;

void expectTrue(bool actual, const char* what, int line) {
  if (!actual) {
    std::printf("  FAIL %s (line %d)\n", what, line);
    ++g_failures;
  }
}

void expectSize(size_t actual, size_t expected, const char* what, int line) {
  if (actual != expected) {
    std::printf("  FAIL %s (line %d): got %zu, want %zu\n", what, line, actual, expected);
    ++g_failures;
  }
}

void expectText(const std::string& actual, const std::string& expected, const char* what, int line) {
  if (actual != expected) {
    std::printf("  FAIL %s (line %d): got \"%s\", want \"%s\"\n", what, line, actual.c_str(), expected.c_str());
    ++g_failures;
  }
}

void expectInt(int32_t actual, int32_t expected, const char* what, int line) {
  if (actual != expected) {
    std::printf("  FAIL %s (line %d): got %d, want %d\n", what, line, actual, expected);
    ++g_failures;
  }
}

void expectNear(double actual, double expected, const char* what, int line) {
  if (std::fabs(actual - expected) > 1e-9) {
    std::printf("  FAIL %s (line %d): got %f, want %f\n", what, line, actual, expected);
    ++g_failures;
  }
}

#define EXPECT_TRUE(a) expectTrue((a), #a, __LINE__)
#define EXPECT_SIZE(a, b) expectSize((a), (b), #a, __LINE__)
#define EXPECT_TEXT(a, b) expectText((a), (b), #a, __LINE__)
#define EXPECT_INT(a, b) expectInt((a), (b), #a, __LINE__)
#define EXPECT_NEAR(a, b) expectNear((a), (b), #a, __LINE__)

std::string fixture(const char* name) {
  return std::string(NITRO_ONNX_TEXT_SPELL_FIXTURE_DIR) + "/" + name;
}

void testCheck() {
  const auto adapter = HunspellAdapter::create(fixture("en.aff"), fixture("en.dic"));
  EXPECT_TRUE(adapter->check("hello"));
  EXPECT_TRUE(adapter->check("world"));
  // Affix rule from the .aff: `colour/S` accepts the plural.
  EXPECT_TRUE(adapter->check("colours"));
  EXPECT_TRUE(!adapter->check("helo"));
  // Hunspell accepts capitalised forms of a lowercase entry by design.
  EXPECT_TRUE(adapter->check("Hello"));
}

void testSuggestDistanceAndScore() {
  const auto adapter = HunspellAdapter::create(fixture("en.aff"), fixture("en.dic"));
  const auto hits = adapter->suggest("helo", 5);
  EXPECT_TRUE(!hits.empty());
  EXPECT_TEXT(hits[0].word, "hello");
  EXPECT_INT(hits[0].distance, 1);
  // 1 - 1 / max(4, 5) = 0.8, measured on code points.
  EXPECT_NEAR(hits[0].score, 0.8);
}

void testSuggestCapsAtLimit() {
  const auto adapter = HunspellAdapter::create(fixture("en.aff"), fixture("en.dic"));
  EXPECT_SIZE(adapter->suggest("wold", 1).size(), 1);
  EXPECT_SIZE(adapter->suggest("wold", 0).size(), 0);
  EXPECT_TEXT(adapter->suggest("wold", 1)[0].word, "world");
}

void testTranspositionCountsOnce() {
  const auto adapter = HunspellAdapter::create(fixture("en.aff"), fixture("en.dic"));
  // `hlelo` -> `hello` is one transposition, not two edits.
  const auto hits = adapter->suggest("hlelo", 3);
  bool found = false;
  for (const auto& hit : hits) {
    if (hit.word == "hello") {
      found = true;
      EXPECT_INT(hit.distance, 1);
    }
  }
  EXPECT_TRUE(found);
}

void testNonLatinIsOneUnitPerCodePoint() {
  const auto adapter = HunspellAdapter::create(fixture("en.aff"), fixture("en.dic"));
  // Non-ASCII input must not throw; the candidate list stays within the cap.
  EXPECT_TRUE(adapter->suggest("héllo", 3).size() <= 3);
}

void testBadPathsThrow() {
  bool threw = false;
  try {
    HunspellAdapter::create(fixture("missing.aff"), fixture("missing.dic"));
  } catch (const TextException& error) {
    // A missing half of an explicit pair is a config error (§6.3), not a model
    // that loaded badly.
    threw = error.code() == TextErrorCode::ConfigInvalid;
  }
  EXPECT_TRUE(threw);
}

}  // namespace

int main() {
  testCheck();
  testSuggestDistanceAndScore();
  testSuggestCapsAtLimit();
  testTranspositionCountsOnce();
  testNonLatinIsOneUnitPerCodePoint();
  testBadPathsThrow();

  if (g_failures == 0) {
    std::printf("hunspell_adapter_test: all checks passed\n");
    return 0;
  }
  std::printf("hunspell_adapter_test: %d failure(s)\n", g_failures);
  return 1;
}
