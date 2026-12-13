// §5.7: dataset parsing, candidate generation/filtering and the frozen
// ordering (candidate score desc -> bytes; suggestion start -> type -> end ->
// original bytes).

#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "base/utf8_offset.hpp"
#include "spell/CjkSpellEngine.hpp"

using namespace nitro::onnx::text;

namespace {

int g_failures = 0;

void check(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL %s\n", what);
    ++g_failures;
  }
}

std::string readFixture(const char* name) {
  std::ifstream file(std::string(NITRO_ONNX_TEXT_FIXTURE_DIR "/spell/") + name);
  std::ostringstream buffer;
  buffer << file.rdbuf();
  return buffer.str();
}

struct Datasets {
  SpellLexicon lexicon;
  SpellConfusion confusion;
  SpellPinyin pinyin;
  bool loaded = false;
};

Datasets loadFixtures() {
  Datasets data;
  data.loaded = data.lexicon.load(readFixture("lexicon-zh.bin")) == SpellDatasetStatus::Ok &&
                data.confusion.load(readFixture("confusion-zh-hans.bin")) == SpellDatasetStatus::Ok &&
                data.pinyin.load(readFixture("pinyin.bin")) == SpellDatasetStatus::Ok;
  return data;
}

void testParsing() {
  SpellLexicon lexicon;
  check(lexicon.load(readFixture("lexicon-zh.bin")) == SpellDatasetStatus::Ok, "lexicon parses");
  check(std::abs(lexicon.total - 690) < 1e-9, "frequencies are summed");
  check(lexicon.load("在\t100\n在\t90\n") == SpellDatasetStatus::DuplicateEntry,
        "duplicate lexicon rows are rejected");
  check(lexicon.load("在\t-1\n") == SpellDatasetStatus::InvalidLine,
        "negative frequencies are rejected");
  check(lexicon.load(std::string("在\t100\n\xff\n")) == SpellDatasetStatus::InvalidUtf8,
        "invalid UTF-8 is rejected");

  SpellConfusion confusion;
  check(confusion.load(readFixture("confusion-zh-hans.bin")) == SpellDatasetStatus::Ok,
        "confusion parses");
  check(std::abs(confusion.maxWeight[0] - 1.0) < 1e-9, "homophone wMax");
  check(std::abs(confusion.maxWeight[1] - 0.2) < 1e-9, "shape wMax is per category");
  check(std::abs(confusion.maxWeight[2] - 0.8) < 1e-9, "word wMax is per category");

  check(confusion.load("homophone\t在\t再\t0\n") == SpellDatasetStatus::InvalidLine,
        "a non-positive weight is rejected");
  check(confusion.load("bogus\t在\t再\t1\n") == SpellDatasetStatus::InvalidLine,
        "an unknown type is rejected");
  check(confusion.load("word\t那个\t哪个\t1\n") == SpellDatasetStatus::Ok,
        "equal-width word rows parse");
  // §5.7 keeps spans replaceable: a width-changing row would shift offsets.
  check(confusion.load("word\t那个\t哪\t1\n") == SpellDatasetStatus::InvalidLine,
        "a width-changing replacement is rejected");
  check(confusion.load("homophone\t在\t再\t1\nhomophone\t在\t再\t2\n") ==
            SpellDatasetStatus::DuplicateEntry,
        "duplicate confusion rows are rejected");

  SpellPinyin pinyin;
  check(pinyin.load(readFixture("pinyin.bin")) == SpellDatasetStatus::Ok, "pinyin parses");
  const std::vector<std::string>* group = pinyin.groupOf("在");
  check(group != nullptr && group->size() == 4, "zai group covers four characters");
  check(pinyin.load("在\tzai4\n在\tzai3\n") == SpellDatasetStatus::DuplicateEntry,
        "duplicate pinyin rows are rejected");
  check(pinyin.load("在在\tzai4\n") == SpellDatasetStatus::InvalidLine,
        "pinyin keys must be one code point");
  check(pinyin.load("在\tZA4\n") == SpellDatasetStatus::InvalidLine,
        "syllables are lower-case letters plus digits");
  // Reload the fixture after the failing parses cleared the maps.
  check(pinyin.load(readFixture("pinyin.bin")) == SpellDatasetStatus::Ok, "fixture reloads");
  const std::vector<std::string>* after = pinyin.groupOf("在");
  check(after != nullptr && after->size() == 4, "zai group covers four characters");
}

const CjkSpellSuggestion* suggestionAt(const std::vector<CjkSpellSuggestion>& suggestions,
                                       int32_t start) {
  for (const auto& suggestion : suggestions) {
    if (suggestion.start == start) return &suggestion;
  }
  return nullptr;
}

void testGeneration() {
  const Datasets data = loadFixtures();
  check(data.loaded, "fixtures load");

  const std::string text = "我在";
  const SpellResult result = checkCjkSpell(data.lexicon, data.confusion, &data.pinyin, text, 5);
  check(result.status == SpellStatus::Ok, "check succeeds");
  check(result.suggestions.size() == 1, "one suggestion for 在");

  const CjkSpellSuggestion* at = suggestionAt(result.suggestions, 1);
  check(at != nullptr, "the suggestion starts at the second code point");
  check(at != nullptr && at->end == 2, "end covers one UTF-16 unit");
  check(at != nullptr && at->original == "在", "original is sliced from the text");
  check(at != nullptr && at->errorType == SpellErrorType::Homophone,
        "the homophone path has priority");

  // 载 is a homophone but missing from the lexicon: filtered, never defaulted.
  const bool hasZai = [&] {
    if (at == nullptr) return true;
    for (const auto& candidate : at->candidates) {
      if (candidate.text == "载") return true;
    }
    return false;
  }();
  check(!hasZai, "an out-of-lexicon candidate is dropped");

  // 在 is a word: its homophone family (仔, ...) is not proposed just because it
  // exists, otherwise every character of ordinary prose would be a suggestion.
  const bool hasZi = [&] {
    if (at == nullptr) return true;
    for (const auto& candidate : at->candidates) {
      if (candidate.text == "仔") return true;
    }
    return false;
  }();
  check(!hasZi, "a known character is not flagged through its homophone family");

  // 再 comes from the homophone row and from the shape row; one candidate, the
  // homophone weight wins the max, and the type is the higher-priority one.
  check(at != nullptr && at->candidates.size() == 1, "one legal candidate survives");
  check(at != nullptr && at->candidates[0].text == "再", "the confusion row drives it");
  check(at != nullptr && at->candidates[0].score == std::log10(90.0 / 690.0),
        "homophone weight 1.0 over wMax 1.0 adds nothing");
  check(at != nullptr && at->candidates[0].score < 0, "log10(freq/total) is negative");

  // maxCandidates truncates inside the suggestion.
  const SpellResult single =
      checkCjkSpell(data.lexicon, data.confusion, &data.pinyin, text, 1);
  check(single.suggestions.size() == 1, "the suggestion count is unchanged");
  check(single.suggestions[0].candidates.size() == 1, "candidates are truncated");
  check(single.suggestions[0].candidates[0].text == "再", "truncation keeps the best");
}

void testWordPath() {
  const Datasets data = loadFixtures();
  const std::string text = "那个";
  const SpellResult result = checkCjkSpell(data.lexicon, data.confusion, &data.pinyin, text, 5);
  check(result.suggestions.size() == 1, "one word-level suggestion");
  const CjkSpellSuggestion& suggestion = result.suggestions[0];
  check(suggestion.start == 0 && suggestion.end == 2, "the span covers two code points");
  check(suggestion.original == "那个", "the span slices the original");
  check(suggestion.errorType == SpellErrorType::Word, "word-level type");
  check(suggestion.candidates.size() == 1 && suggestion.candidates[0].text == "哪个",
        "the word candidate survives");
  // No confusion term for word rows: the score is exactly log10(60/690).
  const double expected = std::log10(60.0 / 690.0);
  check(std::abs(suggestion.candidates[0].score - expected) < 1e-9,
        "word rows add no confusion term");
}

void testOrderingAndShape() {
  const Datasets data = loadFixtures();

  // 地 -> 的 is a shape-only candidate; the weight is normalised by the shape
  // category maximum (0.2), not by 1.
  const SpellResult shape = checkCjkSpell(data.lexicon, data.confusion, &data.pinyin, "地", 5);
  check(shape.suggestions.size() == 1, "one shape suggestion");
  const double expected =
      std::log10(200.0 / 690.0) + std::log10(0.1 / 0.2);
  check(std::abs(shape.suggestions[0].candidates[0].score - expected) < 1e-9,
        "shape weight uses its own category max");

  // Two suggestions sort by start; the level-2 key is errorType.
  const SpellResult mixed = checkCjkSpell(data.lexicon, data.confusion, &data.pinyin, "在地", 5);
  check(mixed.suggestions.size() == 2, "two separate spans");
  check(mixed.suggestions[0].start == 0, "ascending start order");
  check(mixed.suggestions[1].start == 1, "the second span follows");

  // maxCandidates 0 short-circuits after text validation.
  check(checkCjkSpell(data.lexicon, data.confusion, &data.pinyin, "在地", 0).suggestions.empty(),
        "maxCandidates 0 yields no suggestions");
}

// `confusion` is optional in the config, so a checker can be built from a
// lexicon plus a pinyin table alone. The engine has to stay well-defined with an
// empty confusion set: no bySource entries, every maxWeight zero, and a
// homophone candidate that still ranks by its own weight instead of dividing by
// a maximum that was never set.
void testPinyinOnly() {
  const Datasets data = loadFixtures();
  SpellConfusion empty;

  // The unknown-character rule is opt-in: off by default because on name-heavy
  // text it costs 41.9 flagged characters per 1000 (cjk_spell_corpus_test), and a
  // caller that never asked for it should not be handed a page of guesses.
  const SpellResult quiet = checkCjkSpell(data.lexicon, empty, &data.pinyin, "载", 5);
  check(quiet.status == SpellStatus::Ok, "an empty confusion set is not an error");
  check(quiet.suggestions.empty(),
        "an unknown character stays quiet unless the caller opts in");

  // 载 is in the pinyin table but not in the lexicon, so with the switch on it is
  // the character the homophone rule may rewrite; 在 and 再 survive the filter.
  CjkSpellOptions wanted;
  wanted.unknownCharacterCandidates = true;
  const SpellResult result =
      checkCjkSpell(data.lexicon, empty, &data.pinyin, "载", 5, nullptr, wanted);
  check(result.status == SpellStatus::Ok, "the opt-in switch does not change status");
  check(!result.suggestions.empty(), "pinyin alone still produces a suggestion");
  if (!result.suggestions.empty()) {
    check(result.suggestions.front().original == "载", "the pinyin hit covers the character");
    check(result.suggestions.front().errorType == SpellErrorType::Homophone,
          "a pinyin hit is reported as homophone");
    check(!result.suggestions.front().candidates.empty() &&
              result.suggestions.front().candidates.front().text == "在",
          "载 -> 在 survives the lexicon filter with no confusion set");
  }

  // A character the lexicon knows is never rewritten through pinyin alone.
  const SpellResult known = checkCjkSpell(data.lexicon, empty, &data.pinyin, "在", 5);
  check(known.suggestions.empty(), "a known character stays quiet with no confusion set");

  // With neither source there is nothing to propose; the empty result is what
  // load() refuses to construct (see NitroTextCjkSpellChecker::load).
  const SpellResult none = checkCjkSpell(data.lexicon, empty, nullptr, "在", 5);
  check(none.suggestions.empty(), "no source at all yields no suggestions");
}

// The substitution rule: a four-character span the lexicon does not know becomes
// a word after exactly one homophone swap. Four characters only - at two and
// three the rule fires on cross-word boundaries (地把 -> 地霸), which a
// segmenter would separate and this library does not run.
void testSubstitution() {
  SpellLexicon lexicon;
  SpellPinyin pinyin;
  SpellConfusion empty;
  check(lexicon.load("按\t10\n步\t20\n就\t20\n般\t5\n班\t30\n按步就班\t80\n") ==
            SpellDatasetStatus::Ok,
        "substitution lexicon parses");
  check(pinyin.load("按\tan4\n步\tbu4\n就\tjiu4\n般\tban1\n班\tban1\n") ==
            SpellDatasetStatus::Ok,
        "substitution pinyin parses");

  const SpellResult result = checkCjkSpell(lexicon, empty, &pinyin, "按步就般", 5);
  check(result.suggestions.size() == 1, "one span for the four-character span");
  if (!result.suggestions.empty()) {
    const CjkSpellSuggestion& suggestion = result.suggestions.front();
    check(suggestion.start == 0 && suggestion.end == 4, "the span is the non-word, not one char");
    check(suggestion.original == "按步就般", "the original is the non-word");
    check(suggestion.errorType == SpellErrorType::Homophone, "the source is the pinyin table");
    check(suggestion.candidates.size() == 1 && suggestion.candidates[0].text == "按步就班",
          "only the swap that forms a word survives");
  }

  // A word always wins over substitution: the idiom itself produces nothing.
  const SpellResult word = checkCjkSpell(lexicon, empty, &pinyin, "按步就班", 5);
  check(word.suggestions.empty(), "a known word produces nothing");

  // Two-character spans are out of scope by design.
  const SpellResult shortSpan = checkCjkSpell(lexicon, empty, &pinyin, "按般", 5);
  check(shortSpan.suggestions.empty(), "a two-character span is not rewritten");
}

void testBoundaries() {
  const Datasets data = loadFixtures();
  SpellResult result;

  result = checkCjkSpell(data.lexicon, data.confusion, &data.pinyin, "", 5);
  check(result.status == SpellStatus::EmptyText, "an empty string is EMPTY_TEXT");
  result = checkCjkSpell(data.lexicon, data.confusion, &data.pinyin, " \t\n　", 5);
  check(result.status == SpellStatus::EmptyText, "whitespace, including U+3000, is EMPTY_TEXT");
  result = checkCjkSpell(data.lexicon, data.confusion, &data.pinyin, std::string("\xff"), 5);
  check(result.status == SpellStatus::InvalidUtf8, "invalid UTF-8 is reported");
  result = checkCjkSpell(data.lexicon, data.confusion, nullptr, "在地", 5);
  check(result.suggestions.size() == 2, "without pinyin only shape/word paths run");

  result = checkCjkSpell(data.lexicon, data.confusion, &data.pinyin, "abc", 5);
  check(result.suggestions.empty(), "text without hits yields []");
}

}  // namespace

int main() {
  testParsing();
  testGeneration();
  testWordPath();
  testOrderingAndShape();
  testPinyinOnly();
  testSubstitution();
  testBoundaries();
  if (g_failures != 0) {
    std::fprintf(stderr, "%d check(s) failed\n", g_failures);
    return 1;
  }
  std::printf("cjk_spell_test ok\n");
  return 0;
}
