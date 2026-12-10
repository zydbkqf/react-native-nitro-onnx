// Standalone checks for the completion trie (§8.8 / §8.11 / §15.3).
// Build:  cmake -S packages/text -B /tmp/text-build -DNITRO_ONNX_TEXT_BUILD_TESTS=ON
// Run:    /tmp/text-build/trie_completer_test

#include <cstdio>
#include <string>
#include <vector>

#include "completion/trie_completer.hpp"

using namespace nitro::onnx::text;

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

void expectNear(double actual, double expected, const char* what, int line) {
  const double delta = actual - expected < 0 ? expected - actual : actual - expected;
  if (delta > 1e-9) {
    std::printf("  FAIL %s (line %d): got %f, want %f\n", what, line, actual, expected);
    ++g_failures;
  }
}

#define EXPECT_TRUE(a) expectTrue((a), #a, __LINE__)
#define EXPECT_SIZE(a, b) expectSize((a), (b), #a, __LINE__)
#define EXPECT_TEXT(a, b) expectText((a), (b), #a, __LINE__)
#define EXPECT_NEAR(a, b) expectNear((a), (b), #a, __LINE__)

void testPrefixMatch() {
  TrieCompleter trie;
  // `word freq tag` is the jieba shape; the tag is ignored.
  EXPECT_TRUE(trie.build("中国 300 n\n中文 200 nz\n中间 50 f\napple 10 n\n") == CompleterError::None);
  EXPECT_SIZE(trie.size(), 4);

  auto hits = trie.complete("中", 10);
  EXPECT_SIZE(hits.size(), 3);
  // Frequency descending.
  EXPECT_TEXT(hits[0].text, "中国");
  EXPECT_TEXT(hits[1].text, "中文");
  EXPECT_TEXT(hits[2].text, "中间");
  // text is the full entry, never just the suffix.
  EXPECT_TRUE(hits[0].text.rfind("中", 0) == 0);
}

void testScoreNormalisation() {
  TrieCompleter trie;
  EXPECT_TRUE(trie.build("a 100\nab 50\nabc 0\n") == CompleterError::None);
  const auto hits = trie.complete("a", 10);
  EXPECT_SIZE(hits.size(), 3);
  // Normalised to [0, 1] against the dictionary maximum, not raw frequency.
  EXPECT_NEAR(hits[0].score, 1.0);
  EXPECT_NEAR(hits[1].score, 0.5);
  EXPECT_NEAR(hits[2].score, 0.0);
  EXPECT_NEAR(hits[0].frequency, 100.0);
}

void testTieBreakByDictionaryOrder() {
  TrieCompleter trie;
  EXPECT_TRUE(trie.build("foo 7\nfoobar 7\nfoam 7\n") == CompleterError::None);
  const auto hits = trie.complete("fo", 10);
  EXPECT_SIZE(hits.size(), 3);
  // Equal frequencies fall back to lexicographic order.
  EXPECT_TEXT(hits[0].text, "foam");
  EXPECT_TEXT(hits[1].text, "foo");
  EXPECT_TEXT(hits[2].text, "foobar");
}

void testEmptyPrefixAndLimit() {
  TrieCompleter trie;
  EXPECT_TRUE(trie.build("the 900\nof 800\nand 700\nin 600\n") == CompleterError::None);
  // An empty prefix is legal and yields the most frequent entries.
  const auto all = trie.complete("", 10);
  EXPECT_SIZE(all.size(), 4);
  EXPECT_TEXT(all[0].text, "the");

  const auto capped = trie.complete("", 2);
  EXPECT_SIZE(capped.size(), 2);
  EXPECT_TEXT(capped[0].text, "the");
  EXPECT_TEXT(capped[1].text, "of");
  EXPECT_SIZE(trie.complete("", 0).size(), 0);
}

void testMissAndDuplicates() {
  TrieCompleter trie;
  EXPECT_TRUE(trie.build("hello 5\nhello 9\nworld 1\n") == CompleterError::None);
  // A duplicate keeps the higher frequency instead of double-counting.
  EXPECT_SIZE(trie.size(), 2);
  EXPECT_NEAR(trie.complete("hell", 5)[0].score, 1.0);
  // A prefix with no entries yields nothing.
  EXPECT_SIZE(trie.complete("xyz", 5).size(), 0);
}

void testRejectBadDictionaries() {
  TrieCompleter empty;
  EXPECT_TRUE(empty.build("") == CompleterError::EmptyDictionary);
  EXPECT_TRUE(empty.build("\n# just a comment\n   \n") == CompleterError::EmptyDictionary);

  TrieCompleter broken;
  // 0xFF can never start a UTF-8 sequence.
  EXPECT_TRUE(broken.build(std::string("bad\xFF 1\n")) == CompleterError::InvalidLine);
}

void testCommentsAndMissingFrequency() {
  TrieCompleter trie;
  EXPECT_TRUE(trie.build("# header\n\nfoo\nbar\t12\tx\n") == CompleterError::None);
  EXPECT_SIZE(trie.size(), 2);
  const auto hits = trie.complete("f", 5);
  EXPECT_SIZE(hits.size(), 1);
  // No frequency in the file means score 0, which is legal.
  EXPECT_NEAR(hits[0].score, 0.0);
}

}  // namespace

int main() {
  testPrefixMatch();
  testScoreNormalisation();
  testTieBreakByDictionaryOrder();
  testEmptyPrefixAndLimit();
  testMissAndDuplicates();
  testRejectBadDictionaries();
  testCommentsAndMissingFrequency();

  if (g_failures == 0) {
    std::printf("trie_completer_test: all checks passed\n");
    return 0;
  }
  std::printf("trie_completer_test: %d failure(s)\n", g_failures);
  return 1;
}
