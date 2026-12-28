// BIO / BIOES decoding and UTF-16 slicing (design §8.11, §4.6). Pure functions,
// so this runs without a tokenizer or ONNX Runtime.
//
// Build:  cmake -S packages/text -B /tmp/text-build -DNITRO_ONNX_TEXT_BUILD_TESTS=ON
// Run:    /tmp/text-build/token_decoding_test

#include <cstdio>
#include <string>
#include <vector>

#include "base/utf8_offset.hpp"
#include "model/TokenDecoding.hpp"

using namespace nitro::onnx::text;

namespace {

int g_failures = 0;

void check(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL %s\n", what);
    ++g_failures;
  }
}

// Builds words covering `input` word by word, taking the spaces as offsets.
std::vector<WordPrediction> words(const std::string& input, const std::vector<std::pair<std::string, std::string>>& pairs) {
  std::vector<WordPrediction> out;
  std::int32_t cursor = 0;
  for (const auto& [text, label] : pairs) {
    WordPrediction word;
    word.start = cursor;
    word.end = cursor + static_cast<std::int32_t>(text.size());
    word.text = text;
    word.label = label;
    word.score = 0.5f;
    out.push_back(word);
    cursor = word.end + 1;  // skip the single space
  }
  return out;
}

void testBio() {
  const std::string input = "Alice Smith founded Acme";
  const auto decoded = decodeEntities(words(input, {{"Alice", "B-PER"}, {"Smith", "I-PER"},
                                                    {"founded", "O"}, {"Acme", "B-ORG"}}),
                                      input, NerLabelScheme::Bio);
  check(decoded.size() == 2, "BIO: two entities");
  check(decoded[0].label == "PER" && decoded[0].text == "Alice Smith", "BIO: PER spans both words");
  check(decoded[0].start == 0 && decoded[0].end == 11, "BIO: PER offsets");
  check(decoded[1].label == "ORG" && decoded[1].text == "Acme", "BIO: ORG single word");
  check(decoded[1].start == 20 && decoded[1].end == 24, "BIO: ORG offsets");
  check(decoded[0].score == 0.5f, "BIO: entity score is the word mean");
}

void testIllegalTransitions() {
  const std::string input = "a b c";
  // O → I-X must open a new entity, and a type switch must not merge.
  const auto decoded = decodeEntities(words(input, {{"a", "O"}, {"b", "I-PER"}, {"c", "I-LOC"}}),
                                      input, NerLabelScheme::Bio);
  check(decoded.size() == 2, "illegal transitions open new entities");
  check(decoded[0].label == "PER" && decoded[0].text == "b", "I-PER after O stands alone");
  check(decoded[1].label == "LOC" && decoded[1].text == "c", "type switch starts a new entity");
}

void testBioes() {
  const std::string input = "New York is big";
  const auto decoded = decodeEntities(words(input, {{"New", "B-LOC"}, {"York", "E-LOC"},
                                                    {"is", "O"}, {"big", "S-MISC"}}),
                                      input, NerLabelScheme::Bioes);
  check(decoded.size() == 2, "BIOES: two entities");
  check(decoded[0].label == "LOC" && decoded[0].text == "New York", "BIOES: B…E closes one entity");
  check(decoded[1].label == "MISC" && decoded[1].text == "big", "BIOES: S is a single-word entity");

  // An E- that closes nothing is emitted on its own rather than dropped.
  const auto orphan = decodeEntities(words("x y", {{"x", "O"}, {"y", "E-PER"}}), "x y", NerLabelScheme::Bioes);
  check(orphan.size() == 1 && orphan[0].text == "y", "BIOES: orphan E- is kept");
}

void testPlainLabels() {
  // BMP characters: one UTF-16 unit each, so the unit offsets are 甲[0,1], 乙[2,3].
  const std::string input = "甲 乙";
  std::vector<WordPrediction> out;
  WordPrediction first;
  first.start = 0;
  first.end = 1;
  first.text = "甲";
  first.label = "TAG";
  first.score = 0.5f;
  out.push_back(first);
  WordPrediction second;
  second.start = 2;
  second.end = 3;
  second.text = "乙";
  second.label = "TAG";
  second.score = 0.5f;
  out.push_back(second);
  const auto decoded = decodeEntities(out, input, NerLabelScheme::Bio);
  check(decoded.size() == 2 && decoded[0].label == "TAG", "plain labels decode as single tags");
}

void testSlice() {
  check(utf8SliceUtf16("hello", 1, 3) == "el", "ascii slice");
  const std::string emoji = "a😀b";     // 1 + 2 + 1 UTF-16 units
  check(utf8SliceUtf16(emoji, 0, 1) == "a", "slice before a surrogate pair");
  check(utf8SliceUtf16(emoji, 1, 3) == "😀", "slice covering a full pair");
  check(utf8SliceUtf16(emoji, 3, 4) == "b", "slice after a surrogate pair");
  // A boundary inside the pair snaps to the code point, never half a surrogate.
  check(utf8SliceUtf16(emoji, 2, 3).empty(), "start inside a pair yields nothing");
  check(utf8SliceUtf16("abcdef", 4, 99) == "ef", "end is clamped");
  check(utf8SliceUtf16("abcdef", 9, 12).empty(), "start past the end yields nothing");
}

}  // namespace

int main() {
  testBio();
  testIllegalTransitions();
  testBioes();
  testPlainLabels();
  testSlice();
  if (g_failures != 0) {
    std::fprintf(stderr, "%d check(s) failed\n", g_failures);
    return 1;
  }
  std::printf("token_decoding_test ok\n");
  return 0;
}
