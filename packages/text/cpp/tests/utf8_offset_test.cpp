// Standalone checks for the UTF-8 → UTF-16 offset mapper (§4.2 / §4.3).
// Build:  cmake -S packages/text -B /tmp/text-build -DNITRO_ONNX_TEXT_BUILD_TESTS=ON
// Run:    /tmp/text-build/utf8_offset_test

#include <algorithm>
#include <cstdio>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "base/utf8_offset.hpp"

using namespace nitro::onnx::text;

namespace {

int g_failures = 0;

void expectEq(int32_t actual, int32_t expected, const char* what, int line) {
  if (actual != expected) {
    std::printf("  FAIL %s (line %d): got %d, want %d\n", what, line, actual, expected);
    ++g_failures;
  }
}

void expectStr(const std::string& actual, const std::string& expected, const char* what, int line) {
  if (actual != expected) {
    std::printf("  FAIL %s (line %d): got \"%s\", want \"%s\"\n", what, line, actual.c_str(),
                expected.c_str());
    ++g_failures;
  }
}

void expectStatus(OffsetMapStatus actual, OffsetMapStatus expected, const char* what, int line) {
  if (actual != expected) {
    std::printf("  FAIL %s (line %d): got %d, want %d\n", what, line,
                static_cast<int>(actual), static_cast<int>(expected));
    ++g_failures;
  }
}

#define EXPECT_EQ(a, b) expectEq((a), (b), #a, __LINE__)
#define EXPECT_STR(a, b) expectStr((a), (b), #a, __LINE__)
#define EXPECT_STATUS(a, b) expectStatus((a), (b), #a, __LINE__)

void testAscii() {
  const std::string s = "hello world";
  auto r = mapUtf8SpansToUtf16(s, {{0, 5}, {6, 11}});
  EXPECT_STATUS(r.status, OffsetMapStatus::Ok);
  EXPECT_EQ(r.spans[0].start, 0);
  EXPECT_EQ(r.spans[0].end, 5);
  EXPECT_EQ(r.spans[1].start, 6);
  EXPECT_EQ(r.spans[1].end, 11);
}

void testCjk() {
  // 3-byte sequences map to 1 code unit each.
  const std::string s = "中文测试";  // 12 bytes, 4 units
  auto r = mapUtf8SpansToUtf16(s, {{0, 3}, {3, 6}, {6, 12}});
  EXPECT_STATUS(r.status, OffsetMapStatus::Ok);
  EXPECT_EQ(r.spans[0].end, 1);
  EXPECT_EQ(r.spans[1].start, 1);
  EXPECT_EQ(r.spans[1].end, 2);
  EXPECT_EQ(r.spans[2].start, 2);
  EXPECT_EQ(r.spans[2].end, 4);
  EXPECT_EQ(utf16Length(s), 4);
}

void testEmojiSurrogatePair() {
  const std::string emoji = "\xF0\x9F\x98\x80";  // U+1F600 → 2 units
  const std::string s = "a" + emoji + "b";      // 1 + 4 + 1 bytes, 1 + 2 + 1 units
  auto r = mapUtf8SpansToUtf16(s, {{0, 1}, {1, 5}, {5, 6}});
  EXPECT_STATUS(r.status, OffsetMapStatus::Ok);
  EXPECT_EQ(r.spans[0].end, 1);
  EXPECT_EQ(r.spans[1].start, 1);
  EXPECT_EQ(r.spans[1].end, 3);
  EXPECT_EQ(r.spans[2].start, 3);
  EXPECT_EQ(r.spans[2].end, 4);
  EXPECT_EQ(utf16Length(s), 4);
}

void testSentinelForEmptySpan() {
  const std::string s = "abc";
  auto r = mapUtf8SpansToUtf16(s, {{0, 0}, {0, 3}});
  EXPECT_STATUS(r.status, OffsetMapStatus::Ok);
  EXPECT_EQ(r.spans[0].start, -1);
  EXPECT_EQ(r.spans[0].end, -1);
  EXPECT_EQ(r.spans[1].start, 0);
  EXPECT_EQ(r.spans[1].end, 3);
}

void testBoundaryInsideCodePoint() {
  const std::string s = "中";  // bytes [0,3)
  auto r = mapUtf8SpansToUtf16(s, {{0, 1}});
  EXPECT_STATUS(r.status, OffsetMapStatus::BoundaryInsideCodePoint);
  // The offending position is the requested boundary, not the lead byte.
  EXPECT_EQ(static_cast<int32_t>(r.errorByte), 1);
}

void testInvalidSpanOrder() {
  const std::string s = "abcdef";
  auto r = mapUtf8SpansToUtf16(s, {{3, 4}, {1, 2}});
  EXPECT_STATUS(r.status, OffsetMapStatus::InvalidSpan);
}

void testRepeatedStart() {
  // Byte-level BPE can emit two tokens starting at the same position.
  const std::string s = "abcdef";
  auto r = mapUtf8SpansToUtf16(s, {{2, 4}, {2, 6}});
  EXPECT_STATUS(r.status, OffsetMapStatus::Ok);
  EXPECT_EQ(r.spans[0].start, 2);
  EXPECT_EQ(r.spans[1].start, 2);
  EXPECT_EQ(r.spans[1].end, 6);
}

void testInvalidUtf8() {
  // UTF-8 encoded surrogate D800 — must be rejected, not silently replaced (§4.4).
  const std::string surrogate = "\xED\xA0\x80";
  auto r = mapUtf8SpansToUtf16(surrogate, {{0, 3}});
  EXPECT_STATUS(r.status, OffsetMapStatus::InvalidUtf8);
  EXPECT_EQ(utf16Length(surrogate), -1);

  // Overlong two-byte encoding of 'A' (0xC1 0x81).
  const std::string overlong = "\xC1\x81";
  EXPECT_STATUS(validateUtf8(overlong), OffsetMapStatus::InvalidUtf8);

  // Beyond U+10FFFF (0xF4 0x90 0x80 0x80).
  const std::string tooHigh = "\xF4\x90\x80\x80";
  EXPECT_STATUS(validateUtf8(tooHigh), OffsetMapStatus::InvalidUtf8);
}

void testNestedSpansFromByteLevelBpe() {
  // Byte-level BPE merges produce spans that start inside the previous span:
  // (0,3) (0,6) (3,6) for "表情". The mapper must accept nesting.
  const std::string s = "表情";
  auto r = mapUtf8SpansToUtf16(s, {{0, 3}, {0, 6}, {3, 6}, {3, 6}, {6, 6}});
  EXPECT_STATUS(r.status, OffsetMapStatus::Ok);
  EXPECT_EQ(r.spans[0].start, 0);
  EXPECT_EQ(r.spans[0].end, 1);
  EXPECT_EQ(r.spans[1].start, 0);
  EXPECT_EQ(r.spans[1].end, 2);
  EXPECT_EQ(r.spans[2].start, 1);
  EXPECT_EQ(r.spans[2].end, 2);
  EXPECT_EQ(r.spans[3].start, 1);
  EXPECT_EQ(r.spans[3].end, 2);
  EXPECT_EQ(r.spans[4].start, -1);
  EXPECT_EQ(r.spans[4].end, -1);
}

void testEmptyInput() {
  auto r = mapUtf8SpansToUtf16("", {});
  EXPECT_STATUS(r.status, OffsetMapStatus::Ok);
  EXPECT_EQ(static_cast<int32_t>(r.spans.size()), 0);
  EXPECT_EQ(utf16Length(""), 0);
}

void testSpanAtEnd() {
  const std::string s = "ab";
  auto r = mapUtf8SpansToUtf16(s, {{0, 2}, {2, 2}});
  EXPECT_STATUS(r.status, OffsetMapStatus::Ok);
  EXPECT_EQ(r.spans[0].end, 2);
  EXPECT_EQ(r.spans[1].start, -1);
}

// Independent of the production index: the same walk written the straightforward
// way, so comparing against it stays a differential test. `utf8SliceUtf16()` is
// now a thin wrapper over the index and would make the comparison circular.
std::string referenceSlice(std::string_view utf8, int32_t start, int32_t end) {
  if (start < 0) start = 0;
  if (end <= start) return {};
  std::vector<size_t> bytes{0};
  for (size_t i = 0; i < utf8.size();) {
    const unsigned char b = static_cast<unsigned char>(utf8[i]);
    const size_t step = b < 0x80 ? 1 : (b < 0xE0 ? 2 : (b < 0xF0 ? 3 : 4));
    i = std::min(i + step, utf8.size());
    bytes.push_back(i);
    if (step == 4) bytes.push_back(i);
  }
  const size_t total = bytes.size() - 1;
  const size_t begin = std::min<size_t>(static_cast<size_t>(start), total);
  const size_t finish = std::min<size_t>(static_cast<size_t>(end), total);
  if (finish <= begin) return {};
  return std::string(utf8.substr(bytes[begin], bytes[finish] - bytes[begin]));
}

void testEmptySliceHasData() {
  // An empty slice must still point into the text. A default-constructed view has
  // a null data(), and std::string::append(data(), 0) is not a defined call - the
  // punctuation reassembly appends exactly these empty pieces.
  const std::string s = "abc";
  const Utf16ByteIndex index(s);
  EXPECT_EQ(std::string_view().data() == nullptr ? 1 : 0, 1);
  EXPECT_EQ(index.slice(0, 0).data() == nullptr ? 1 : 0, 0);
  EXPECT_EQ(index.slice(1, 1).data() == nullptr ? 1 : 0, 0);
  EXPECT_EQ(index.slice(9, 12).data() == nullptr ? 1 : 0, 0);
  EXPECT_STR(std::string(index.slice(1, 1)), "");
  std::string out;
  const std::string_view empty = index.slice(2, 2);
  out.append(empty.data(), empty.size());
  EXPECT_STR(out, "");
}

void testByteIndexUnitCount() {
  const std::string s = "a" + std::string("\xF0\x9F\x98\x80") + "\xE4\xB8\xAD";  // a + emoji + 中
  const Utf16ByteIndex index(s);
  EXPECT_EQ(index.unitCount(), utf16Length(s));
  EXPECT_EQ(index.unitCount(), 4);
}

void testByteIndexMatchesPerCallSlice() {
  // Mixed widths, read through one index: every answer must equal the
  // single-shot helper, including the clamping and mid-pair cases.
  // Literals are split so a hex escape cannot swallow the next ASCII character.
  const std::string s = "a\xF0\x9F\x98\x80" "\xE4\xB8\xAD" "bc" "\xC3\xA9";  // a 😀 中 b c é
  const Utf16ByteIndex index(s);
  const std::vector<std::pair<int32_t, int32_t>> ranges = {
      {0, 1}, {1, 3}, {3, 4}, {0, 4}, {4, 6}, {0, 8}, {2, 3}, {-5, 2}, {7, 99}, {9, 12}, {3, 3}};
  for (const auto& [start, end] : ranges) {
    EXPECT_STR(std::string(index.slice(start, end)), referenceSlice(s, start, end));
  }
  EXPECT_STR(std::string(index.slice(1, 3)), "\xF0\x9F\x98\x80");
  EXPECT_STR(std::string(index.slice(4, 6)), "bc");
}

void testByteIndexManySpans() {
  // 2000 sentences over ~200 KB. One index keeps this linear; rebuilding the
  // boundary table per span would rescan the whole text every time.
  std::string text;
  std::vector<Utf16Span> spans;
  int32_t units = 0;
  for (int i = 0; i < 2000; ++i) {
    const std::string digits = std::to_string(i);
    const std::string body = "SENT" + digits + " \xE4\xB8\xAD\xF0\x9F\x98\x80 ";
    text += body;
    // "SENT" + digits, then a space, 中, 😀 (two units) and a space.
    const int32_t d = static_cast<int32_t>(digits.size());
    spans.push_back(Utf16Span{units, units + 4 + d});
    units += 9 + d;
  }
  const Utf16ByteIndex index(text);
  EXPECT_EQ(index.unitCount(), units);
  bool allMatch = true;
  for (const Utf16Span& span : spans) {
    if (index.slice(span.start, span.end) != referenceSlice(text, span.start, span.end)) {
      allMatch = false;
      break;
    }
  }
  if (!allMatch) {
    std::printf("  FAIL indexed slice differs from per-call slice on a %zu-byte text\n", text.size());
    ++g_failures;
  }
}

}  // namespace

int main() {
  testAscii();
  testCjk();
  testEmojiSurrogatePair();
  testSentinelForEmptySpan();
  testBoundaryInsideCodePoint();
  testInvalidSpanOrder();
  testRepeatedStart();
  testInvalidUtf8();
  testNestedSpansFromByteLevelBpe();
  testEmptyInput();
  testSpanAtEnd();
  testEmptySliceHasData();
  testByteIndexUnitCount();
  testByteIndexMatchesPerCallSlice();
  testByteIndexManySpans();

  if (g_failures == 0) {
    std::printf("utf8_offset: all checks passed\n");
    return 0;
  }
  std::printf("utf8_offset: %d failure(s)\n", g_failures);
  return 1;
}
