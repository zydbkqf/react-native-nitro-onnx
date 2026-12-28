#include "punctuation/PunctuationChunker.hpp"

#include <algorithm>

#include "utf8proc.h"

namespace nitro::onnx::text {
namespace {

/** Code point boundary tables: `bytes[i]` / `utf16[i]` for code point `i`. */
struct CodePointTable {
  std::vector<size_t> bytes;
  std::vector<int32_t> utf16;
};

bool buildTable(std::string_view utf8, CodePointTable* table) {
  table->bytes.assign(1, 0);
  table->utf16.assign(1, 0);
  const auto* bytes = reinterpret_cast<const utf8proc_uint8_t*>(utf8.data());
  const auto total = static_cast<utf8proc_ssize_t>(utf8.size());
  size_t pos = 0;
  int32_t utf16 = 0;
  while (pos < utf8.size()) {
    utf8proc_int32_t cp = 0;
    const utf8proc_ssize_t step = utf8proc_iterate(bytes + pos, total - static_cast<utf8proc_ssize_t>(pos), &cp);
    if (step < 0) return false;
    pos += static_cast<size_t>(step);
    utf16 += cp >= 0x10000 ? 2 : 1;
    table->bytes.push_back(pos);
    table->utf16.push_back(utf16);
  }
  return true;
}

/** Index of a UTF-16 boundary in the table, or `table.utf16.size()` when it is not one. */
size_t boundaryIndex(const CodePointTable& table, int32_t utf16) {
  const auto it = std::lower_bound(table.utf16.begin(), table.utf16.end(), utf16);
  if (it == table.utf16.end() || *it != utf16) return table.utf16.size();
  return static_cast<size_t>(it - table.utf16.begin());
}

struct Segment {
  int32_t start = 0;
  int32_t end = 0;
  bool word = false;
};

}  // namespace

PunctuationChunkResult chunkPunctuationInput(std::string_view utf8,
                                             const std::vector<Utf16Span>& wordSpans,
                                             size_t maxCodePoints) {
  PunctuationChunkResult result;
  CodePointTable table;
  if (!buildTable(utf8, &table)) {
    result.status = PunctuationChunkStatus::InvalidUtf8;
    result.errorByte = utf8.size();
    return result;
  }
  if (maxCodePoints == 0) maxCodePoints = 1;

  const int32_t totalUtf16 = table.utf16.back();
  std::vector<Segment> segments;
  int32_t cursor = 0;
  for (const Utf16Span& span : wordSpans) {
    if (span.start < cursor || span.end < span.start || span.end > totalUtf16) {
      result.status = PunctuationChunkStatus::InvalidSpan;
      result.errorByte = utf8.size();
      return result;
    }
    if (span.start > cursor) segments.push_back({cursor, span.start, false});
    if (span.end > span.start) segments.push_back({span.start, span.end, true});
    cursor = span.end;
  }
  if (cursor < totalUtf16) segments.push_back({cursor, totalUtf16, false});

  int32_t chunkStart = 0;
  size_t chunkCodePoints = 0;

  auto flush = [&](int32_t end) {
    if (end <= chunkStart) {
      chunkStart = end;
      chunkCodePoints = 0;
      return;
    }
    const size_t first = boundaryIndex(table, chunkStart);
    const size_t last = boundaryIndex(table, end);
    PunctuationChunk chunk;
    chunk.byteStart = table.bytes[first];
    chunk.byteEnd = table.bytes[last];
    chunk.utf16Start = chunkStart;
    chunk.utf16End = end;
    chunk.codePoints = last - first;
    result.chunks.push_back(chunk);
    chunkStart = end;
    chunkCodePoints = 0;
  };

  for (const Segment& segment : segments) {
    const size_t first = boundaryIndex(table, segment.start);
    const size_t last = boundaryIndex(table, segment.end);
    if (first == table.bytes.size() || last == table.bytes.size()) {
      // A span landing inside a surrogate pair is not a code-point boundary;
      // reject it instead of indexing the one-past-end byte entry.
      result.status = PunctuationChunkStatus::InvalidSpan;
      result.errorByte = utf8.size();
      result.chunks.clear();
      return result;
    }
    const size_t codePoints = last - first;
    if (codePoints == 0) continue;

    if (codePoints > maxCodePoints) {
      if (segment.word) {
        // A single word token longer than the model window: the design refuses
        // a second-level split, so this is an input error (INPUT_TOO_LONG).
        result.status = PunctuationChunkStatus::TokenTooLong;
        result.errorByte = table.bytes[first];
        result.chunks.clear();
        return result;
      }
      // Whitespace has no word boundary to preserve; split at code points,
      // filling whatever room the current chunk still has first and leaving the
      // last piece pending so the next word can share it.
      size_t i = first;
      const size_t room = maxCodePoints - chunkCodePoints;
      if (room > 0 && chunkStart < segment.start) {
        const size_t take = std::min(room, last - i);
        chunkCodePoints += take;
        i += take;
        if (i < last) flush(table.utf16[i]);
      }
      while (i < last) {
        const size_t take = std::min(maxCodePoints, last - i);
        chunkStart = table.utf16[i];
        chunkCodePoints = take;
        if (i + take < last) flush(table.utf16[i + take]);
        i += take;
      }
      continue;
    }

    if (chunkCodePoints + codePoints > maxCodePoints) flush(segment.start);
    chunkCodePoints += codePoints;
  }
  flush(totalUtf16);
  return result;
}

}  // namespace nitro::onnx::text
