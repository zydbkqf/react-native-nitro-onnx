// Checks on the confusion set that actually ships (dict-zh-confusion), not on a
// fixture. Two things are being proven here: the file parses, and every row can
// do what the README says it does - reach stage 2 with a candidate the lexicon
// keeps. A row whose target word is missing from the packaged jieba table would
// load fine and then never produce a suggestion, which is the "declared, not
// implemented" failure this dataset exists to avoid.
//
// Build:  cmake -S packages/text -B /tmp/textbuild -DNITRO_ONNX_TEXT_BUILD_TESTS=ON
// Run:    /tmp/textbuild/zh_confusion_bundled_test

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "TextErrors.hpp"
#include "spell/CjkSpellEngine.hpp"

using namespace nitro::onnx::text;

#ifndef NITRO_ONNX_TEXT_ZH_DICT_DIR
#define NITRO_ONNX_TEXT_ZH_DICT_DIR ""
#endif
#ifndef NITRO_ONNX_TEXT_JIEBA_DICT_DIR
#define NITRO_ONNX_TEXT_JIEBA_DICT_DIR ""
#endif

namespace {

int g_failures = 0;

void check(bool ok, const std::string& what) {
  if (!ok) {
    std::printf("  FAIL %s\n", what.c_str());
    ++g_failures;
  }
}

std::string readFile(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  std::ostringstream buffer;
  buffer << file.rdbuf();
  return buffer.str();
}

// jieba.dict.utf8 is `word freq tag`; the frequency column is what a candidate
// needs to survive stage 2.
size_t codePoints(const std::string& text) {
  size_t count = 0;
  for (unsigned char byte : text) {
    if ((byte & 0xC0) != 0x80) ++count;
  }
  return count;
}

}  // namespace

int main() {
  const std::string bytes =
      readFile(std::string(NITRO_ONNX_TEXT_ZH_DICT_DIR) + "/confusion-zh-hans.bin");
  check(!bytes.empty(), "the packaged confusion set is readable");
  if (bytes.empty()) return 1;

  SpellConfusion confusion;
  check(confusion.load(bytes) == SpellDatasetStatus::Ok, "the packaged confusion set parses");

  // Every row is word-level: a character row would fire on correct text too, and
  // a shipped default must not do that.
  size_t rows = 0;
  for (const auto& [source, entries] : confusion.bySource) {
    if (entries.size() != 1) check(false, "one row per source: " + source);
    for (const auto& entry : entries) {
      ++rows;
      check(entry.type == SpellErrorType::Word, "word type: " + source);
      check(entry.width >= 2, "word row is at least two code points: " + source);
      check(codePoints(entry.from) == entry.width, "width matches the source: " + source);
      check(codePoints(entry.to) == entry.width, "the replacement keeps the width: " + source);
      check(entry.from != entry.to, "a row never proposes itself: " + source);
      check(entry.weight > 0, "weight is positive: " + source);
    }
  }
  // A file truncated to a few rows would pass every per-row check above.
  check(rows >= 100, "the set is a usable default, not a sample (" + std::to_string(rows) + " rows)");

  // The lexicon half of the contract: stage 2 drops any candidate the word list
  // does not know, so a target word outside jieba makes its row unreachable.
  // This loads the shipped file through the real parser rather than a local one:
  // the reader now tolerates jieba's `word freq tag` (space-separated, third
  // column ignored), and that tolerance is exactly what has to be true for the
  // packaged dictionary to double as the bundled lexicon.
  SpellLexicon lexicon;
  check(lexicon.load(readFile(std::string(NITRO_ONNX_TEXT_JIEBA_DICT_DIR) + "/jieba.dict.utf8")) ==
            SpellDatasetStatus::Ok,
        "the packaged jieba dictionary parses as a lexicon");
  check(lexicon.frequency.size() > 300000,
        "the lexicon keeps the whole dictionary (" + std::to_string(lexicon.frequency.size()) + " entries)");
  check(lexicon.frequency.count("按部就班") == 1, "the lexicon knows the corrected form");
  check(lexicon.total > 0, "lexicon total is usable");

  size_t unreachable = 0;
  for (const auto& [source, entries] : confusion.bySource) {
    for (const auto& entry : entries) {
      const auto hit = lexicon.frequency.find(entry.to);
      if (hit == lexicon.frequency.end() || hit->second <= 0) {
        ++unreachable;
        std::printf("  UNREACHABLE %s -> %s\n", entry.from.c_str(), entry.to.c_str());
      }
    }
  }
  check(unreachable == 0, "every target word is in the packaged dictionary");

  // End to end: a wrong form in a sentence yields the correct one, and the
  // correct form yields nothing at the same span.

  const SpellResult wrong = checkCjkSpell(lexicon, confusion, nullptr, "他们按步就班地推进项目", 5);
  check(wrong.status == SpellStatus::Ok, "check ok on the wrong form");
  check(wrong.suggestions.size() == 1, "one span for one wrong form");
  if (!wrong.suggestions.empty()) {
    const auto& suggestion = wrong.suggestions.front();
    check(suggestion.original == "按步就班", "the span is the wrong form");
    // UTF-16 half-open span over "他们按步就班地推进项目": 他们 is 2 units.
    check(suggestion.start == 2, "span starts after the two leading characters");
    check(suggestion.end == 6, "span covers the four wrong characters");
    check(!suggestion.candidates.empty() && suggestion.candidates.front().text == "按部就班",
          "the corrected spelling ranks first");
  }

  const SpellResult correct = checkCjkSpell(lexicon, confusion, nullptr, "他们按部就班地推进项目", 5);
  check(correct.status == SpellStatus::Ok, "check ok on the correct form");
  check(correct.suggestions.empty(), "the correct spelling yields no suggestion");

  // The pinyin table half: it ships so `suggest` has homophone candidates out of
  // the box. The parser already refuses anything but one code point and an ASCII
  // syllable; what is worth pinning here is that the file is the whole
  // 通用规范汉字表 and that the spelling conventions survived the conversion.
  SpellPinyin pinyin;
  check(pinyin.load(readFile(std::string(NITRO_ONNX_TEXT_ZH_DICT_DIR) + "/pinyin.bin")) ==
            SpellDatasetStatus::Ok,
        "the packaged pinyin table parses");
  check(pinyin.byChar.size() >= 8000,
        "the table covers the 通用规范汉字表 (" + std::to_string(pinyin.byChar.size()) + " characters)");
  const auto syllableOf = [&pinyin](const char* character) {
    const auto found = pinyin.byChar.find(character);
    return found == pinyin.byChar.end() ? std::string("<missing>") : found->second;
  };
  check(syllableOf("的") == "de", "a neutral tone keeps no digit, got " + syllableOf("的"));
  check(syllableOf("女") == "nv3", "u-umlaut is written v, got " + syllableOf("女"));
  check(syllableOf("嗯") == "ng4", "a syllabic nasal stays letters, got " + syllableOf("嗯"));
  const std::vector<std::string>* group = pinyin.groupOf("她");
  check(group != nullptr && std::find(group->begin(), group->end(), "他") != group->end(),
        "a tone-free group is shared across tones");

  // The pinyin path on real data: 按步就般 is not a word, and one homophone swap
  // (般 -> 班) turns it into the dictionary word 按步就班. Both characters are
  // known words on their own, so a per-character rule would flag them in every
  // sentence; the substitution rule only fires on the non-word span.
  const SpellResult homophone = checkCjkSpell(lexicon, confusion, &pinyin, "按步就般", 5);
  check(homophone.status == SpellStatus::Ok, "check ok on a homophone-substituted span");
  check(homophone.suggestions.size() == 1, "one span for one wrong word");
  if (!homophone.suggestions.empty()) {
    const auto& suggestion = homophone.suggestions.front();
    check(suggestion.start == 0 && suggestion.end == 4, "the span covers the four characters");
    check(suggestion.errorType == SpellErrorType::Homophone, "the source is the pinyin table");
    check(std::any_of(suggestion.candidates.begin(), suggestion.candidates.end(),
                      [](const SpellCandidate& candidate) { return candidate.text == "按步就班"; }),
          "按步就般 -> 按步就班 is proposed");
  }

  // Ordinary prose with no curated row stays quiet: 加 is a word, so its
  // homophone family (家, ...) is not a suggestion.
  const SpellResult quiet = checkCjkSpell(lexicon, confusion, &pinyin, "加", 5);
  check(quiet.suggestions.empty(), "a known character on its own is not flagged");

  // A name character the dictionary does not know is the case the opt-in switch
  // exists for: silent by default, a homophone family when asked.
  const SpellResult nameDefault = checkCjkSpell(lexicon, confusion, &pinyin, "燚", 5);
  check(nameDefault.suggestions.empty(), "a rare name character is silent by default");
  CjkSpellOptions optIn;
  optIn.unknownCharacterCandidates = true;
  const SpellResult nameOptIn = checkCjkSpell(lexicon, confusion, &pinyin, "燚", 5, nullptr, optIn);
  check(!nameOptIn.suggestions.empty(), "opting in flags the rare name character");

  if (g_failures == 0) std::printf("zh_confusion_bundled_test: all checks passed\n");
  return g_failures == 0 ? 0 : 1;
}