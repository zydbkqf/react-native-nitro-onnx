// Checks on the confusion set that actually ships (dict-zh-confusion), not on a
// fixture. Two things are being proven here: the file parses, and every row can
// do what the README says it does - reach stage 2 with a candidate the lexicon
// keeps. A row whose target word is missing from the packaged jieba table would
// load fine and then never produce a suggestion, which is the "declared, not
// implemented" failure this dataset exists to avoid.
//
// Build:  cmake -S packages/text -B /tmp/textbuild -DNITRO_ONNX_TEXT_BUILD_TESTS=ON
// Run:    /tmp/textbuild/zh_confusion_bundled_test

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
std::unordered_map<std::string, double> readJiebaFrequencies() {
  std::unordered_map<std::string, double> frequency;
  std::ifstream file(std::string(NITRO_ONNX_TEXT_JIEBA_DICT_DIR) + "/jieba.dict.utf8");
  std::string line;
  while (std::getline(file, line)) {
    const size_t first = line.find(' ');
    if (first == std::string::npos) continue;
    const size_t second = line.find(' ', first + 1);
    if (second == std::string::npos) continue;
    frequency.emplace(line.substr(0, first), std::stod(line.substr(first + 1, second - first - 1)));
  }
  return frequency;
}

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
  const auto frequency = readJiebaFrequencies();
  check(!frequency.empty(), "the packaged jieba dictionary is readable");
  size_t unreachable = 0;
  for (const auto& [source, entries] : confusion.bySource) {
    for (const auto& entry : entries) {
      const auto hit = frequency.find(entry.to);
      if (hit == frequency.end() || hit->second <= 0) {
        ++unreachable;
        std::printf("  UNREACHABLE %s -> %s\n", entry.from.c_str(), entry.to.c_str());
      }
    }
  }
  check(unreachable == 0, "every target word is in the packaged dictionary");

  // End to end: a wrong form in a sentence yields the correct one, and the
  // correct form yields nothing at the same span.
  SpellLexicon lexicon;
  for (const auto& [word, freq] : frequency) lexicon.frequency.emplace(word, freq);
  lexicon.total = 0;
  for (const auto& [word, freq] : lexicon.frequency) lexicon.total += freq;
  check(lexicon.total > 0, "lexicon total is usable");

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

  if (g_failures == 0) std::printf("zh_confusion_bundled_test: all checks passed\n");
  return g_failures == 0 ? 0 : 1;
}