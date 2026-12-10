// Character vocabulary parsing for punctuation restoration (P1 §3.15).

#include <cstdio>
#include <string>

#include "punctuation/PunctuationVocab.hpp"

using namespace nitro::onnx::text;

namespace {

int g_failures = 0;

void check(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++g_failures;
  }
}

void checkStatus(const VocabParseResult& result, VocabStatus expected, const char* what) {
  if (result.status != expected) {
    std::fprintf(stderr, "FAIL: %s (status %d, expected %d, line %zu)\n", what, static_cast<int>(result.status),
                 static_cast<int>(expected), result.errorLine);
    ++g_failures;
  }
}

void testPlainOrder() {
  const auto result = parsePunctuationVocab("[PAD]\n[UNK]\na\nb\n \n# comment\nc\n");
  checkStatus(result, VocabStatus::Ok, "plain order status");
  check(result.vocab.size() == 5, "plain order size");
  check(result.vocab.padId == 0, "pad id");
  check(result.vocab.unkId == 1, "unk id");
  check(result.vocab.idFor(static_cast<int32_t>('a')) == 2, "id for a");
  check(result.vocab.idFor(static_cast<int32_t>('c')) == 4, "id for c");
}

void testExplicitIds() {
  const auto result = parsePunctuationVocab("[PAD]\t0\n[UNK]\t1\nb\t3\na\t2\n");
  checkStatus(result, VocabStatus::Ok, "explicit ids status");
  check(result.vocab.tokens.size() == 4, "explicit ids size");
  check(result.vocab.tokens[2] == "a", "explicit id 2");
  check(result.vocab.tokens[3] == "b", "explicit id 3");
  check(result.vocab.idFor(static_cast<int32_t>('b')) == 3, "explicit id lookup");
}

void testBadIds() {
  const auto duplicate = parsePunctuationVocab("[PAD]\t0\n[UNK]\t0\na\t1\n");
  checkStatus(duplicate, VocabStatus::NonContiguousIds, "duplicate id");

  const auto gap = parsePunctuationVocab("[PAD]\t0\n[UNK]\t1\na\t3\n");
  checkStatus(gap, VocabStatus::NonContiguousIds, "id gap");

  const auto mixed = parsePunctuationVocab("[PAD]\t0\n[UNK]\na\n");
  checkStatus(mixed, VocabStatus::InvalidLine, "partially specified ids");

  const auto text = parsePunctuationVocab("[PAD]\n[UNK]\na one\n");
  checkStatus(text, VocabStatus::InvalidLine, "non-numeric id");
}

void testPositionalTokens() {
  const auto multi = parsePunctuationVocab("[PAD]\n[UNK]\nab\n");
  checkStatus(multi, VocabStatus::MultiCodePointToken, "multi code point token");

  const auto bracketed = parsePunctuationVocab("[PAD]\n[UNK]\n[unused1]\na\n");
  checkStatus(bracketed, VocabStatus::Ok, "other special tokens are allowed");
  check(bracketed.vocab.idFor(static_cast<int32_t>('a')) == 3, "special token keeps the id sequence");

  const auto noUnk = parsePunctuationVocab("[PAD]\na\n");
  checkStatus(noUnk, VocabStatus::Ok, "missing unk is legal");
  check(noUnk.vocab.unkId == -1, "no unk id");
  check(noUnk.vocab.idFor(static_cast<int32_t>('z')) == -1, "missing unk falls through");
}

void testCjkAndInvalidUtf8() {
  const auto cjk = parsePunctuationVocab("[PAD]\n[UNK]\n\u4eca\n\u5929\n");
  checkStatus(cjk, VocabStatus::Ok, "cjk tokens");
  check(cjk.vocab.idFor(0x4ECA) == 2, "cjk id lookup");

  const auto broken = parsePunctuationVocab("[PAD]\n[UNK]\na\n\xFF\n");
  checkStatus(broken, VocabStatus::InvalidUtf8, "invalid utf8 token");

  const auto empty = parsePunctuationVocab("");
  checkStatus(empty, VocabStatus::Ok, "empty vocab is legal at parse");
  check(empty.vocab.size() == 0, "empty vocab size");
}

}  // namespace

int main() {
  testPlainOrder();
  testExplicitIds();
  testBadIds();
  testPositionalTokens();
  testCjkAndInvalidUtf8();

  if (g_failures == 0) {
    std::printf("punctuation_vocab_test: all checks passed\n");
    return 0;
  }
  std::fprintf(stderr, "punctuation_vocab_test: %d failure(s)\n", g_failures);
  return 1;
}
