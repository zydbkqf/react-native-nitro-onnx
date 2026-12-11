// ------------------------------------------------------------------------------
// UTF-8 → UTF-16 offset mapping for the Text base layer (ONNX_TEXT).
//
// Tokenizer offsets arrive as UTF-8 byte offsets; the public contract exposes
// UTF-16 code unit offsets against the original JS string (P0-design §4.2).
// Mapping needs no Unicode tables: sequence length alone decides whether a
// code point occupies one or two UTF-16 units.
// ------------------------------------------------------------------------------

#ifndef NITRO_ONNX_TEXT_UTF8_OFFSET_HPP
#define NITRO_ONNX_TEXT_UTF8_OFFSET_HPP

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

namespace nitro::onnx::text {

/** A UTF-16 half-open range. `{-1, -1}` marks a token with no source span. */
struct Utf16Span {
  int32_t start = -1;
  int32_t end = -1;

  friend bool operator==(const Utf16Span&, const Utf16Span&) = default;
};

/** Byte range as produced by the tokenizer adapter. */
struct ByteSpan {
  size_t start = 0;
  size_t end = 0;
};

enum class OffsetMapStatus {
  Ok,
  /** Input is not well-formed UTF-8 (bad continuation, overlong, surrogate, out of range). */
  InvalidUtf8,
  /** A span is reversed, exceeds the buffer, or the spans are not non-decreasing. */
  InvalidSpan,
  /**
   * A span boundary falls inside a multi-byte sequence. Offsets must sit on
   * code point boundaries (§4.2); this is an adapter bug, not a text bug.
   */
  BoundaryInsideCodePoint,
};

struct OffsetMapResult {
  OffsetMapStatus status = OffsetMapStatus::Ok;
  /** Byte index where validation failed; `utf8.size()` when the failure is at the end. */
  size_t errorByte = 0;
  std::vector<Utf16Span> spans;
};

/**
 * Maps UTF-8 byte spans onto UTF-16 code unit spans in one pass over the text.
 * Spans may nest (byte-level BPE merges start inside a previous span), so only
 * start and end need to be non-decreasing; the pass resolves every distinct
 * boundary in order, using O(spans) memory beyond the output vector.
 *
 * `keepSentinel`: when true, spans whose bytes are empty (`start == end`) map to
 * `{-1, -1}` — the convention for special / padding / prefix tokens, which
 * carry no source text. When false, empty spans map to a zero-length span at
 * the current position.
 */
OffsetMapResult mapUtf8SpansToUtf16(std::string_view utf8,
                                    const std::vector<ByteSpan>& spans,
                                    bool keepSentinel = true);

/** UTF-16 length of a valid UTF-8 string; returns -1 when the input is invalid. */
int64_t utf16Length(std::string_view utf8);

/**
 * Slices a UTF-8 string by UTF-16 code unit offsets, the inverse of the mapping
 * above. `end` is clamped to the string and both ends snap to code point
 * boundaries, so the result never holds half a surrogate pair (§4.6).
 */
/**
 * UTF-16 unit index → UTF-8 byte offset, built once per text.
 *
 * `utf8SliceUtf16()` builds this index per call, so slicing S spans over a text
 * of T units costs O(S × T). Callers that slice many spans of the same text
 * (per-sentence LID, sentence-level rewriting) should build the index once:
 * one pass over the text, then O(1) per span, i.e. O(T + S).
 *
 * Holds a non-owning view of the text; the caller must keep it alive.
 */
class Utf16ByteIndex {
 public:
  explicit Utf16ByteIndex(std::string_view utf8);

  /** Total UTF-16 code units, equal to `text.length` on the JS side. */
  int32_t unitCount() const { return static_cast<int32_t>(bytes_.size() - 1); }

  /**
   * Byte range of `[start, end)`. Both ends are clamped to the text, and a
   * boundary inside a surrogate pair resolves to the code point edge, matching
   * `utf8SliceUtf16()`; callers validate boundaries before slicing.
   *
   * The result is always a view into the text, so `data()` is non-null even when
   * the range is empty, as long as the indexed text is a real buffer (`std::string`
   * satisfies this, including when empty). A default-constructed `string_view` is
   * never returned: its `data()` is null, and `append(data(), 0)` is not a defined
   * call.
   */
  std::string_view slice(int32_t start, int32_t end) const;

 private:
  std::string_view utf8_;
  /** `bytes_[u]` is the byte offset of UTF-16 unit `u`; see `.cpp`. */
  std::vector<size_t> bytes_;
};

/** Convenience wrapper: one text, one slice. Prefer `Utf16ByteIndex` in loops. */
std::string utf8SliceUtf16(std::string_view utf8, int32_t start, int32_t end);

/** Strict UTF-8 validation used by the adapter before any offset work. */
OffsetMapStatus validateUtf8(std::string_view utf8, size_t* errorByte = nullptr);

/**
 * True when the string holds only Unicode whitespace (Zs/Zl/Zp plus ASCII
 * tab/newline, which are Cc). Shared by the lemma and CJK spell boundaries so
 * U+3000 is EMPTY_TEXT rather than a token.
 */
bool isBlankText(std::string_view utf8);

}  // namespace nitro::onnx::text

#endif  // NITRO_ONNX_TEXT_UTF8_OFFSET_HPP
