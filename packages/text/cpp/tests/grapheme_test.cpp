// Extended grapheme cluster boundaries (UAX #29) used by punctuation restore
// (P1 §5.2, §3.9).

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "assets/json.hpp"
#include "base/grapheme.hpp"
#include "utf8proc.h"

using namespace nitro::onnx::text;
using nitro::onnx::text::assets::JsonValue;
using nitro::onnx::text::assets::parseJson;

namespace {

int g_failures = 0;

void check(bool ok, const std::string& what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++g_failures;
  }
}

void checkOffsets(const GraphemeBoundaries& boundaries, const std::vector<int32_t>& expected, const char* what) {
  check(boundaries.status == GraphemeStatus::Ok, what);
  if (boundaries.status != GraphemeStatus::Ok) {
    std::fprintf(stderr, "  status=%d errorByte=%zu\n", static_cast<int>(boundaries.status), boundaries.errorByte);
    return;
  }
  if (boundaries.offsets != expected) {
    std::fprintf(stderr, "FAIL: %s offsets=", what);
    for (const int32_t value : boundaries.offsets) std::fprintf(stderr, "%d ", value);
    std::fprintf(stderr, "expected=");
    for (const int32_t value : expected) std::fprintf(stderr, "%d ", value);
    std::fprintf(stderr, "\n");
    ++g_failures;
  }
}

void testEmptyAndAscii() {
  checkOffsets(graphemeBoundaries(""), {0}, "empty");
  checkOffsets(graphemeBoundaries("abc"), {0, 1, 2, 3}, "ascii");
}

void testCombiningMarks() {
  // "e" + COMBINING ACUTE ACCENT: one visible character.
  checkOffsets(graphemeBoundaries("e\xCC\x81"), {0, 2}, "single combining mark");
  checkOffsets(graphemeBoundaries("a\xCC\x81\xCC\x82"), {0, 3}, "stacked combining marks");
  checkOffsets(graphemeBoundaries("a\xCC\x81"
                                 "b"),
               {0, 2, 3}, "combining mark then base");
}

void testEmojiSequences() {
  // U+1F468 ZWJ U+1F469 ZWJ U+1F467 ZWJ U+1F466: 11 UTF-16 units, one cluster.
  const std::string family = "\xF0\x9F\x91\xA8\xE2\x80\x8D\xF0\x9F\x91\xA9\xE2\x80\x8D\xF0\x9F\x91\xA7\xE2\x80\x8D\xF0\x9F\x91\xA6";
  checkOffsets(graphemeBoundaries(family), {0, 11}, "ZWJ family");
  checkOffsets(graphemeBoundaries("a" + family + "b"), {0, 1, 12, 13}, "family inside ascii");

  // "☺" + VARIATION SELECTOR-16.
  checkOffsets(graphemeBoundaries("\xE2\x98\xBA\xEF\xB8\x8F"), {0, 2}, "variation selector");

  // Two regional indicators: one flag, 4 UTF-16 units.
  checkOffsets(graphemeBoundaries("\xF0\x9F\x87\xA8\xF0\x9F\x87\xB3"), {0, 4}, "regional indicator pair");
  // Three indicators: pair + single.
  checkOffsets(graphemeBoundaries("\xF0\x9F\x87\xA8\xF0\x9F\x87\xB3\xF0\x9F\x87\xA8"), {0, 4, 6},
               "odd regional indicators");
}

void testControlAndHangul() {
  // CR × LF stays one cluster (GB3); the newline breaks elsewhere.
  checkOffsets(graphemeBoundaries("a\r\nb"), {0, 1, 3, 4}, "crlf");
  // Hangul jamo L + V + T join into one syllable.
  checkOffsets(graphemeBoundaries("\xE1\x84\x80\xE1\x85\xA1\xE1\x86\xA8"), {0, 3}, "hangul jamo");
}

void testInvalidUtf8() {
  const GraphemeBoundaries broken = graphemeBoundaries("abc\xFF");
  check(broken.status == GraphemeStatus::InvalidUtf8, "invalid utf8 status");
  check(broken.errorByte == 3, "invalid utf8 error byte");
  check(broken.offsets.empty(), "invalid utf8 leaves no table");
  check(!isGraphemeBoundary(broken, 0), "invalid table rejects boundaries");
}

void testLookup() {
  const GraphemeBoundaries family = graphemeBoundaries("a\xF0\x9F\x91\xA8\xE2\x80\x8D\xF0\x9F\x91\xA9\xE2\x80\x8D\xF0\x9F\x91\xA7\xE2\x80\x8D\xF0\x9F\x91\xA6"
                                                      "b");
  check(isGraphemeBoundary(family, 0), "lookup start");
  check(isGraphemeBoundary(family, 1), "lookup before family");
  check(!isGraphemeBoundary(family, 2), "inside family (surrogate)");
  check(!isGraphemeBoundary(family, 6), "inside family (ZWJ)");
  check(isGraphemeBoundary(family, 12), "lookup after family");
  check(isGraphemeBoundary(family, 13), "lookup end");
  check(!isGraphemeBoundary(family, 14), "past end");
  check(!isGraphemeBoundary(family, -1), "negative");
}

// `minLength` counts these, so the count has to differ from both the byte
// count and the code point count exactly where a user would count differently
// (P2-gaps §7.2).
void testCount() {
  check(graphemeCount("") == 0, "count empty");
  check(graphemeCount("abc") == 3, "count ascii");
  // "é" as base + combining mark: one character, two code points, three bytes.
  check(graphemeCount("e\xCC\x81") == 1, "count combining mark");
  // ZWJ family: four emoji, seven code points, eleven UTF-16 units.
  check(graphemeCount("\xF0\x9F\x91\xA8\xE2\x80\x8D\xF0\x9F\x91\xA9\xE2\x80\x8D\xF0\x9F\x91\xA7\xE2\x80\x8D\xF0\x9F\x91\xA6") == 1,
        "count zwj family");
  check(graphemeCount("\xF0\x9F\x87\xA8\xF0\x9F\x87\xB3") == 1, "count flag");
  // A threshold sitting between the two readings must land on the visible one.
  check(graphemeCount("e\xCC\x81"
                      "x") == 2,
        "count mixed");
  check(graphemeCount("abc\xFF") == -1, "count invalid utf8");
}

// The revision label is a contract with provenance, so it must come from the
// table that actually ran, not from a comment someone forgot to update.
void testRevision() {
  const std::string expected = std::string("unicode-") + utf8proc_unicode_version();
  check(std::string(kGraphemeRevision) == expected, "revision matches utf8proc");
}

// Shared golden fixture: the same UTF-16 offsets and cluster counts are asserted
// on desktop, iOS and Android against one vendored utf8proc table, so the three
// platforms cannot drift into three definitions of a grapheme cluster.
#ifndef NITRO_ONNX_TEXT_FIXTURE_DIR
#error "NITRO_ONNX_TEXT_FIXTURE_DIR must point at tests/fixtures"
#endif

std::string readFixtureFile(const std::string& path) {
  std::FILE* file = std::fopen(path.c_str(), "rb");
  if (file == nullptr) return {};
  std::string out;
  char buffer[4096];
  while (const std::size_t read = std::fread(buffer, 1, sizeof(buffer), file)) out.append(buffer, read);
  std::fclose(file);
  return out;
}

void testGoldenFixture() {
  const std::string source = readFixtureFile(std::string(NITRO_ONNX_TEXT_FIXTURE_DIR) + "/grapheme-golden.json");
  check(!source.empty(), "grapheme-golden.json reads");
  if (source.empty()) return;

  const JsonValue document = parseJson(source, "grapheme-golden.json");

  const JsonValue* version = document.find("unicodeVersion");
  const std::string tableVersion = utf8proc_unicode_version();
  check(version != nullptr && version->isString() && version->string() == tableVersion,
        "fixture unicodeVersion matches the vendored table");

  const JsonValue* cases = document.find("cases");
  check(cases != nullptr && cases->isArray() && !cases->items().empty(), "fixture has cases");
  if (cases == nullptr || !cases->isArray()) return;

  for (const JsonValue& entry : cases->items()) {
    const JsonValue* inputValue = entry.find("input");
    const JsonValue* countValue = entry.find("expectedCount");
    const JsonValue* offsetsValue = entry.find("expectedOffsets");
    check(inputValue != nullptr && inputValue->isString(), "case declares input");
    check(countValue != nullptr && countValue->isNumber(), "case declares expectedCount");
    check(offsetsValue != nullptr && offsetsValue->isArray(), "case declares expectedOffsets");
    if (inputValue == nullptr || countValue == nullptr || offsetsValue == nullptr) continue;

    const std::string input = inputValue->string();
    const GraphemeBoundaries boundaries = graphemeBoundaries(input);
    const std::string label = "fixture case: " + input;

    check(boundaries.status == GraphemeStatus::Ok, label + ": status ok");
    if (boundaries.status != GraphemeStatus::Ok) continue;

    std::vector<int32_t> expectedOffsets;
    for (const JsonValue& point : offsetsValue->items()) expectedOffsets.push_back(static_cast<int32_t>(point.uint64()));
    check(boundaries.offsets == expectedOffsets, label + ": UTF-16 offsets match");

    const auto expectedCount = static_cast<int64_t>(countValue->uint64());
    check(graphemeCount(input) == expectedCount, label + ": cluster count matches");
    check(static_cast<int64_t>(boundaries.offsets.size()) - 1 == expectedCount,
          label + ": offsets table size agrees with count");
  }
}

}  // namespace

int main() {
  testEmptyAndAscii();
  testCombiningMarks();
  testEmojiSequences();
  testControlAndHangul();
  testInvalidUtf8();
  testLookup();
  testCount();
  testRevision();
  testGoldenFixture();

  if (g_failures == 0) {
    std::printf("grapheme_test: all checks passed\n");
    return 0;
  }
  std::fprintf(stderr, "grapheme_test: %d failure(s)\n", g_failures);
  return 1;
}
