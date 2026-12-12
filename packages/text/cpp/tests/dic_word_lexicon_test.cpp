// The headword list parser. What matters is the boundary: which lines are
// headwords, which are affix data, and what a file with nothing usable in it means.
#include <cstdio>
#include <string>
#include <string_view>

#include "morph/DicWordLexicon.hpp"

namespace {

using namespace nitro::onnx::text::morph;

int failures = 0;

void check(bool condition, std::string_view what) {
  if (condition) return;
  std::fprintf(stderr, "FAIL %.*s\n", static_cast<int>(what.size()), what.data());
  ++failures;
}

void expectDrop(std::string_view bytes, std::string_view what) {
  check(DicWordLexicon::fromDicBytes(bytes) == nullptr, what);
}

}  // namespace

int main() {
  // The real header: a count line, then `word/FLAGS`. The count is not trusted (it
  // is a count of lines, not of words this build can use) but must not become a word.
  {
    const auto lexicon = DicWordLexicon::fromDicBytes("3\nfocus/GDS\nbias/G\n0th\n");
    check(lexicon != nullptr, "a header and two words parse");
    if (lexicon != nullptr) {
      check(lexicon->size() == 2, "the count line and the digit-only line are not words");
      check(lexicon->contains("focus"), "the headword before the slash is kept");
      check(lexicon->contains("bias"), "a word without flags is kept");
      check(!lexicon->contains("/GDS"), "the flag block is not part of the word");
      check(!lexicon->contains("Focus"), "lookup is case-sensitive; callers lowercase");
    }
  }

  // A file whose first line is a word, not a count: dropping it would lose a word
  // silently, so the shape of the line decides, not its position.
  {
    const auto lexicon = DicWordLexicon::fromDicBytes("apple\nafter\n");
    check(lexicon != nullptr && lexicon->contains("apple") && lexicon->contains("after"),
          "a missing count line does not cost the first word");
  }

  // CRLF, blank lines and a trailing newline: a Windows-edited dictionary is still
  // a dictionary.
  {
    const auto lexicon = DicWordLexicon::fromDicBytes("2\r\nwalk/G\r\n\r\nrun/D\r\n");
    check(lexicon != nullptr && lexicon->size() == 2, "CRLF and blank lines are handled");
    check(lexicon != nullptr && lexicon->contains("walk"), "the carriage return is not part of the word");
  }

  // Case is folded on the way in: en_US carries "Monday/..." style entries and the
  // analyzer only ever asks about lowercase spellings.
  {
    const auto lexicon = DicWordLexicon::fromDicBytes("1\nMonday\n");
    check(lexicon != nullptr && lexicon->contains("monday"), "headwords are lowercased on load");
  }

  // Hyphens survive inside a word; a leading one is rejected outright (no surface
  // starts with a hyphen) and a trailing one is dropped, because the headword is
  // what the rules would generate from and those never end in "-".
  {
    const auto lexicon = DicWordLexicon::fromDicBytes("3\nwell-known\n-hyphen\ntrailing-\n");
    check(lexicon != nullptr && lexicon->contains("well-known"), "an inner hyphen is part of the word");
    check(lexicon != nullptr && !lexicon->contains("-hyphen"), "a leading hyphen is not a headword");
    check(lexicon != nullptr && lexicon->contains("trailing") && !lexicon->contains("trailing-"),
          "a trailing hyphen is dropped, not kept");
  }

  // Nothing usable: a caller that got a lexicon back would blame the rules for
  // every wrong answer instead of the data.
  expectDrop("", "empty bytes are not a lexicon");
  expectDrop("0\n", "a count with no words is not a lexicon");
  expectDrop("3\n0th\n12th\n//\n", "digit-only and slash-only lines are not words");

  // Duplicates collapse: 49k lines of en_US are read into a set.
  {
    const auto lexicon = DicWordLexicon::fromDicBytes("4\nsame\nsame\nother\nother\n");
    check(lexicon != nullptr && lexicon->size() == 2, "repeated headwords count once");
  }

  if (failures != 0) {
    std::fprintf(stderr, "%d failure(s)\n", failures);
    return 1;
  }
  std::printf("dic_word_lexicon: all checks passed\n");
  return 0;
}