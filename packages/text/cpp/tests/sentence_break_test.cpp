// Golden checks for the sentence splitter (§4.7.1). Each case asserts both the
// number of sentences and the exact span positions.
//
// Build:  cmake -S packages/text -B /tmp/text-build -DNITRO_ONNX_TEXT_BUILD_TESTS=ON
// Run:    /tmp/text-build/sentence_break_test

#include <cstdio>
#include <string>
#include <vector>

#include "base/sentence_break.hpp"

using namespace nitro::onnx::text;

namespace {

int g_failures = 0;

// UTF-16 offset for a byte offset in valid UTF-8 text.
int32_t utf16OffsetOf(const std::string& s, size_t bytePos) {
  int32_t units = 0;
  for (size_t i = 0; i < bytePos && i < s.size();) {
    const unsigned char b = static_cast<unsigned char>(s[i]);
    if (b < 0x80) {
      ++units;
      i += 1;
    } else if (b < 0xE0) {
      ++units;
      i += 2;
    } else if (b < 0xF0) {
      ++units;
      i += 3;
    } else {
      units += 2;  // surrogate pair
      i += 4;
    }
  }
  return units;
}

struct Expected {
  const char* input;
  std::vector<const char*> sentences;
};

// Locates each expected sentence in order and compares against the real spans.
void expectSpans(const Expected& tc, int line, const SentenceBreakOptions& options = {}) {
  const std::string input = tc.input;
  auto r = splitSentences(input, options);

  if (r.status != SentenceBreakStatus::Ok) {
    std::printf("  FAIL [%s] status %d\n", tc.input, static_cast<int>(r.status));
    ++g_failures;
    return;
  }
  if (r.spans.size() != tc.sentences.size()) {
    std::printf("  FAIL [%s]: got %zu sentences, want %zu\n", tc.input, r.spans.size(),
                tc.sentences.size());
    for (const auto& s : r.spans) {
      std::printf("    got [%d,%d)\n", s.start, s.end);
    }
    ++g_failures;
    return;
  }

  size_t cursor = 0;
  for (size_t i = 0; i < tc.sentences.size(); ++i) {
    const std::string want = tc.sentences[i];
    const size_t at = input.find(want, cursor);
    if (at == std::string::npos) {
      std::printf("  FAIL [%s]: expected \"%s\" not found\n", tc.input, want.c_str());
      ++g_failures;
      return;
    }
    const int32_t wantStart = utf16OffsetOf(input, at);
    const int32_t wantEnd = utf16OffsetOf(input, at + want.size());
    if (r.spans[i].start != wantStart || r.spans[i].end != wantEnd) {
      std::printf("  FAIL [%s] #%zu: got [%d,%d), want [%d,%d) \"%s\"\n", tc.input, i,
                  r.spans[i].start, r.spans[i].end, wantStart, wantEnd, want.c_str());
      ++g_failures;
    }
    cursor = at + want.size();
  }
  (void)line;
}

#define EXPECT_SPANS(...) expectSpans(Expected{__VA_ARGS__}, __LINE__)

AbbreviationDictionary parseTableOrDie(const char* text) {
  AbbreviationDictionary dict;
  size_t errorLine = 0;
  const auto status = AbbreviationDictionary::parse(text, dict, errorLine);
  if (status != AbbreviationParseStatus::Ok) {
    std::printf("  FAIL fixture parse: status %d line %zu\n", static_cast<int>(status), errorLine);
    ++g_failures;
  }
  return dict;
}

void testBuiltinAbbreviations() {
  const AbbreviationDictionary en = AbbreviationDictionary::builtinEnglish();
  SentenceBreakOptions options;
  options.abbreviations = &en;
  options.language = "en";

  // v7.3 split "Dr." into its own sentence; the builtin table suppresses it.
  expectSpans(Expected{"Dr. Smith arrived. He left.", {"Dr. Smith arrived.", "He left."}},
              __LINE__, options);
  // "Inc." is suppressed, so the following sentence joins (documented behavior).
  expectSpans(Expected{"Acme Inc. He left.", {"Acme Inc. He left."}}, __LINE__, options);
  // "etc." before lowercase is already SB8; the table must not change that.
  expectSpans(Expected{"He said etc. and left.", {"He said etc. and left."}}, __LINE__, options);
  // Dot-less spellings are listed as well as the dotted forms.
  // Lowercase after the period already stays joined by SB8, so these only
  // guard the table from changing that Unicode baseline.
  expectSpans(Expected{"She has a PhD. then left.", {"She has a PhD. then left."}}, __LINE__, options);
  expectSpans(Expected{"She holds a BA. in arts.", {"She holds a BA. in arts."}}, __LINE__, options);
  expectSpans(Expected{"He is an MD. at the clinic.", {"He is an MD. at the clinic."}}, __LINE__, options);
  expectSpans(Expected{"The UK. economy grew.", {"The UK. economy grew."}}, __LINE__, options);

  // Uppercase after the period is the discriminating case: without the table
  // SB11 would break after the abbreviation period, so a joined single span
  // only holds if the abbreviation entry actually suppresses the break.
  expectSpans(Expected{"She has a PhD. Then she left.", {"She has a PhD. Then she left."}},
              __LINE__, options);
  expectSpans(Expected{"She holds a BA. In arts.", {"She holds a BA. In arts."}},
              __LINE__, options);
  expectSpans(Expected{"He is an MD. At the clinic.", {"He is an MD. At the clinic."}},
              __LINE__, options);
  expectSpans(Expected{"The UK. Economy grew.", {"The UK. Economy grew."}},
              __LINE__, options);

  // Off must stay byte-for-byte identical to P0 v7.3.
  SentenceBreakOptions off;
  expectSpans(Expected{"Dr. Smith arrived. He left.",
                       {"Dr.", "Smith arrived.", "He left."}},
              __LINE__, off);
  // Without the entries the uppercase abbreviations still break at their
  // period; the joined on-table cases above therefore depend on the table.
  expectSpans(Expected{"She has a PhD. Then she left.",
                       {"She has a PhD.", "Then she left."}},
              __LINE__, off);
  expectSpans(Expected{"She holds a BA. In arts.",
                       {"She holds a BA.", "In arts."}},
              __LINE__, off);
  expectSpans(Expected{"He is an MD. At the clinic.",
                       {"He is an MD.", "At the clinic."}},
              __LINE__, off);
  expectSpans(Expected{"The UK. Economy grew.",
                       {"The UK.", "Economy grew."}},
              __LINE__, off);
}

void testCustomTableReplacesBuiltin() {
  AbbreviationDictionary table = parseTableOrDie("Inc\n");
  SentenceBreakOptions options;
  options.abbreviations = &table;
  options.language = "en";

  // Only "Inc" exists: "Dr." is no longer suppressed, proving full replacement.
  expectSpans(Expected{"Dr. Smith arrived. He left.",
                       {"Dr.", "Smith arrived.", "He left."}},
              __LINE__, options);
  expectSpans(Expected{"Acme Inc. He left.", {"Acme Inc. He left."}}, __LINE__, options);

  AbbreviationDictionary allow = parseTableOrDie("Inc\t\tallow\n");
  SentenceBreakOptions allowOptions;
  allowOptions.abbreviations = &allow;
  allowOptions.language = "en";
  expectSpans(Expected{"Acme Inc. He left.", {"Acme Inc.", "He left."}}, __LINE__, allowOptions);
}

void testLanguageScopedEntries() {
  AbbreviationDictionary frOnly = parseTableOrDie("Dr\tfr\n");
  SentenceBreakOptions asEn;
  asEn.abbreviations = &frOnly;
  asEn.language = "en-US";
  expectSpans(Expected{"Dr. Smith arrived. He left.",
                       {"Dr.", "Smith arrived.", "He left."}},
              __LINE__, asEn);

  SentenceBreakOptions asFr;
  asFr.abbreviations = &frOnly;
  asFr.language = "fr";
  expectSpans(Expected{"Dr. Smith arrived. He left.", {"Dr. Smith arrived.", "He left."}},
              __LINE__, asFr);
}

void testTableParseErrors() {
  auto expectError = [](const char* text, AbbreviationParseStatus want, int line) {
    AbbreviationDictionary dict;
    size_t errorLine = 0;
    const auto status = AbbreviationDictionary::parse(text, dict, errorLine);
    if (status != want) {
      std::printf("  FAIL parse error case at line %d: got %d want %d\n", line,
                  static_cast<int>(status), static_cast<int>(want));
      ++g_failures;
    }
  };

  expectError("Dr\nDr\n", AbbreviationParseStatus::DuplicateEntry, __LINE__);
  expectError("Dr\t\tsuppress\nDr\t\tallow\n", AbbreviationParseStatus::ContradictoryEntry,
              __LINE__);
  expectError("Dr\ten\tsilence\n", AbbreviationParseStatus::InvalidAction, __LINE__);
  expectError("# only comments\n\n", AbbreviationParseStatus::EmptyTable, __LINE__);
  expectError("Dr\t\ten\textra\n", AbbreviationParseStatus::InvalidColumnCount, __LINE__);
  expectError("Dr\xFF\n", AbbreviationParseStatus::InvalidUtf8, __LINE__);
}

void testAbbreviationWithSpace() {
  EXPECT_SPANS("Dr. Smith arrived. He left.", {"Dr.", "Smith arrived.", "He left."});
}

void testInitialsDoNotSplit() {
  EXPECT_SPANS("U.S.A. is big.", {"U.S.A. is big."});
}

void testLowerAfterDot() {
  EXPECT_SPANS("e.g. this one.", {"e.g. this one."});
}

void testDecimalNumber() {
  EXPECT_SPANS("Price is 3.14 dollars.", {"Price is 3.14 dollars."});
  EXPECT_SPANS("Up 1.5%.", {"Up 1.5%."});
}

void testClosingQuoteThenUpper() {
  EXPECT_SPANS("\"Hi.\" Then he left.", {"\"Hi.\"", "Then he left."});
}

void testBracketThenUpper() {
  EXPECT_SPANS("(see note.) Done.", {"(see note.)", "Done."});
}

void testTerminatorRun() {
  EXPECT_SPANS("Wait?!! Really.", {"Wait?!!", "Really."});
}

void testCjkFullStop() {
  EXPECT_SPANS("等等。然后走了。", {"等等。", "然后走了。"});
}

void testCjkContinuedComma() {
  EXPECT_SPANS("一、二、三。然后走了。", {"一、二、三。", "然后走了。"});
}

void testListMarkers() {
  EXPECT_SPANS("1. First", {"1.", "First"});
  EXPECT_SPANS("A. First", {"A.", "First"});
}

void testParagraphSeparators() {
  EXPECT_SPANS("Line one\nLine two", {"Line one", "Line two"});
  EXPECT_SPANS("a\r\nb", {"a", "b"});
  EXPECT_SPANS("a\r\n\r\nb", {"a", "b"});
}

void testTrimSurroundingWhitespace() {
  const std::string s = "  Hi.   There.  ";
  auto r = splitSentences(s);
  if (r.status != SentenceBreakStatus::Ok || r.spans.size() != 2) {
    std::printf("  FAIL trim: %zu sentences\n", r.spans.size());
    ++g_failures;
    return;
  }
  if (r.spans[0].start != 2 || r.spans[0].end != 5 || r.spans[1].start != 8 ||
      r.spans[1].end != 14) {
    std::printf("  FAIL trim: [%d,%d) [%d,%d)\n", r.spans[0].start, r.spans[0].end,
                r.spans[1].start, r.spans[1].end);
    ++g_failures;
  }
}

void testEmojiStaysInSentence() {
  const std::string s = "Hi \xF0\x9F\x98\x80 there. Bye.";
  auto r = splitSentences(s);
  if (r.spans.size() != 2) {
    std::printf("  FAIL emoji: %zu sentences\n", r.spans.size());
    ++g_failures;
    return;
  }
  // "Hi \xF0\x9F\x98\x80 there." is 12 UTF-16 units: the surrogate pair counts as 2.
  if (r.spans[0].start != 0 || r.spans[0].end != 12) {
    std::printf("  FAIL emoji: [%d,%d)\n", r.spans[0].start, r.spans[0].end);
    ++g_failures;
  }
}

void testEmptyAndSpacesOnly() {
  if (!splitSentences("").spans.empty()) {
    std::printf("  FAIL empty input\n");
    ++g_failures;
  }
  if (!splitSentences("   \n\t ").spans.empty()) {
    std::printf("  FAIL whitespace-only input\n");
    ++g_failures;
  }
}

void testInvalidUtf8() {
  auto r = splitSentences(std::string("\xE4\xB8"));  // truncated 3-byte sequence
  if (r.status != SentenceBreakStatus::InvalidUtf8 || r.errorByte != 0) {
    std::printf("  FAIL invalid utf8: status %d byte %zu\n", static_cast<int>(r.status),
                r.errorByte);
    ++g_failures;
  }
}

void testNoIndexCrash() {
  // Latin-1 degree sign (a category So, unknown class) next to ATerm must not
  // trigger an out-of-range look-behind.
  auto r = splitSentences("\xC2\xB0. A");
  if (r.status != SentenceBreakStatus::Ok) {
    std::printf("  FAIL unknown-class lookbehind\n");
    ++g_failures;
  }
}

}  // namespace

int main() {
  testAbbreviationWithSpace();
  testBuiltinAbbreviations();
  testCustomTableReplacesBuiltin();
  testLanguageScopedEntries();
  testTableParseErrors();
  testInitialsDoNotSplit();
  testLowerAfterDot();
  testDecimalNumber();
  testClosingQuoteThenUpper();
  testBracketThenUpper();
  testTerminatorRun();
  testCjkFullStop();
  testCjkContinuedComma();
  testListMarkers();
  testParagraphSeparators();
  testTrimSurroundingWhitespace();
  testEmojiStaysInSentence();
  testEmptyAndSpacesOnly();
  testInvalidUtf8();
  testNoIndexCrash();

  if (g_failures == 0) {
    std::printf("sentence_break: all checks passed\n");
    return 0;
  }
  std::printf("sentence_break: %d failure(s)\n", g_failures);
  return 1;
}
