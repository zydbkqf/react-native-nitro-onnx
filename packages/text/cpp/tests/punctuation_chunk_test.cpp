// Punctuation chunking: word-boundary splitting with a code point budget
// (P1 §5.2). No model and no jieba needed: spans are supplied directly.

#include <cstdio>
#include <initializer_list>
#include <string>
#include <utility>
#include <vector>

#include "base/utf8_offset.hpp"
#include "punctuation/PunctuationChunker.hpp"

using namespace nitro::onnx::text;

namespace {

int g_failures = 0;

void check(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++g_failures;
  }
}

std::vector<Utf16Span> spans(std::initializer_list<std::pair<int32_t, int32_t>> pairs) {
  std::vector<Utf16Span> out;
  for (const auto& pair : pairs) out.push_back({pair.first, pair.second});
  return out;
}

// Every chunk must tile [0, utf16Length) without gaps or overlap, and its byte
// range must slice to exactly the same text as its UTF-16 range.
void checkShape(const PunctuationChunkResult& result, const std::string& text) {
  check(result.status == PunctuationChunkStatus::Ok, "chunk status");
  if (result.status != PunctuationChunkStatus::Ok) {
    std::fprintf(stderr, "  status=%d errorByte=%zu\n", static_cast<int>(result.status), result.errorByte);
    return;
  }
  int32_t cursor = 0;
  for (const auto& chunk : result.chunks) {
    check(chunk.utf16Start == cursor, "chunk continuity");
    check(chunk.byteStart <= chunk.byteEnd, "byte order");
    check(chunk.utf16End > chunk.utf16Start, "non-empty chunk");
    if (chunk.utf16Start != cursor) {
      std::fprintf(stderr, "  chunk starts at %d, expected %d\n", chunk.utf16Start, cursor);
      return;
    }
    const std::string byBytes = text.substr(chunk.byteStart, chunk.byteEnd - chunk.byteStart);
    const std::string byUnits = utf8SliceUtf16(text, chunk.utf16Start, chunk.utf16End);
    check(byBytes == byUnits, "byte range agrees with utf16 range");
    cursor = chunk.utf16End;
  }
  check(cursor == static_cast<int32_t>(utf16Length(text)), "chunks cover the input");
}

void testAsciiWordBoundary() {
  const std::string text = "hello world foo";
  checkShape(chunkPunctuationInput(text, spans({{0, 5}, {6, 11}, {12, 15}}), 12), text);
  const auto result = chunkPunctuationInput(text, spans({{0, 5}, {6, 11}, {12, 15}}), 12);
  check(result.chunks.size() == 2, "one break at a word boundary");
  if (result.chunks.size() == 2) {
    check(result.chunks[0].utf16End == 12, "first chunk keeps the gap");
    check(result.chunks[0].codePoints == 12, "first chunk code points");
    check(result.chunks[1].utf16Start == 12, "second chunk starts at the word");
    check(result.chunks[1].codePoints == 3, "second chunk code points");
  }
}

void testExactFitAndSingleChunk() {
  const std::string text = "abc";
  const auto result = chunkPunctuationInput(text, spans({{0, 3}}), 3);
  check(result.status == PunctuationChunkStatus::Ok, "exact fit status");
  check(result.chunks.size() == 1, "exact fit is one chunk");
  if (result.chunks.size() == 1) check(result.chunks[0].codePoints == 3, "exact fit code points");

  const std::string empty = "";
  checkShape(chunkPunctuationInput(empty, {}, 480), empty);
}

void testOverLongWordFails() {
  const std::string text = "abcdefgh ij";
  const auto result = chunkPunctuationInput(text, spans({{0, 8}, {9, 11}}), 4);
  check(result.status == PunctuationChunkStatus::TokenTooLong, "over-long word status");
  check(result.errorByte == 0, "over-long word byte");
  check(result.chunks.empty(), "over-long word drops chunks");
}

void testOverLongGapIsSplit() {
  const std::string text = std::string("a") + std::string(20, ' ') + "b";
  const auto result = chunkPunctuationInput(text, spans({{0, 1}, {21, 22}}), 5);
  checkShape(result, text);
  // 1 word + 20 spaces + 1 word over a budget of 5: 5 chunks (the gap splits).
  check(result.chunks.size() == 5, "gap split chunk count");
}

void testCjkAndSurrogate() {
  const std::string cjk = "今天天气很好。明天也不错。";
  std::vector<Utf16Span> ones;
  for (int32_t i = 0; i < static_cast<int32_t>(utf16Length(cjk)); ++i) ones.push_back({i, i + 1});
  checkShape(chunkPunctuationInput(cjk, ones, 8), cjk);
  const auto cjkResult = chunkPunctuationInput(cjk, ones, 8);
  check(cjkResult.chunks.size() == 2, "cjk chunk count");
  if (cjkResult.chunks.size() == 2) {
    check(cjkResult.chunks[0].codePoints == 8, "cjk first chunk code points");
    check(cjkResult.chunks[1].codePoints == 5, "cjk second chunk code points");
  }

  // Emoji is two UTF-16 units but one code point: the budget counts code points.
  const std::string emoji = "\xF0\x9F\x98\x80\xF0\x9F\x98\x80\xF0\x9F\x98\x80";
  const auto result = chunkPunctuationInput(emoji, spans({{0, 2}, {2, 4}, {4, 6}}), 2);
  check(result.status == PunctuationChunkStatus::Ok, "emoji status");
  check(result.chunks.size() == 2, "emoji chunk count");
  if (result.chunks.size() == 2) check(result.chunks[0].codePoints == 2, "emoji code points");
  check(static_cast<int32_t>(utf16Length(cjk)) == 13, "cjk utf16 length");
}

void testInvalidUtf8AndSpans() {
  const auto broken = chunkPunctuationInput("ab\xFF", spans({{0, 2}}), 4);
  check(broken.status == PunctuationChunkStatus::InvalidUtf8, "invalid utf8 status");

  const auto reversed = chunkPunctuationInput("abc", spans({{0, 3}, {2, 1}}), 4);
  check(reversed.status == PunctuationChunkStatus::InvalidSpan, "reversed span");

  const auto beyond = chunkPunctuationInput("abc", spans({{0, 5}}), 4);
  check(beyond.status == PunctuationChunkStatus::InvalidSpan, "span beyond text");

  // Zero budget is clamped to 1 so the loop always advances; the object layer
  // rejects it as CONFIG_INVALID before it gets here.
  const auto zeroBudget = chunkPunctuationInput("abc", spans({{0, 3}}), 0);
  check(zeroBudget.status == PunctuationChunkStatus::TokenTooLong, "zero budget rejects a longer word");
  const auto oneChar = chunkPunctuationInput("a b", spans({{0, 1}, {2, 3}}), 0);
  checkShape(oneChar, "a b");
}

}  // namespace

int main() {
  testAsciiWordBoundary();
  testExactFitAndSingleChunk();
  testOverLongWordFails();
  testOverLongGapIsSplit();
  testCjkAndSurrogate();
  testInvalidUtf8AndSpans();

  if (g_failures == 0) {
    std::printf("punctuation_chunk_test: all checks passed\n");
    return 0;
  }
  std::fprintf(stderr, "punctuation_chunk_test: %d failure(s)\n", g_failures);
  return 1;
}
