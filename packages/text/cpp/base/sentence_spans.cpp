#include "base/sentence_spans.hpp"

#include "base/utf8_offset.hpp"

namespace nitro::onnx::text {
namespace {

const char* describe(SpanCheckError error) {
  switch (error) {
    case SpanCheckError::Reversed: return "ends before it starts";
    case SpanCheckError::Empty: return "is empty";
    case SpanCheckError::OutOfRange: return "is outside the text";
    case SpanCheckError::Overlap: return "starts before the previous span ends";
    case SpanCheckError::BoundaryInsideCodePoint: return "splits a code point";
    case SpanCheckError::Ok: break;
  }
  return "";
}

SpanCheck fail(SpanCheckError error, size_t index, int32_t offset = 0) {
  SpanCheck check;
  check.error = error;
  check.index = index;
  check.offset = offset;
  return check;
}

// Structure needs one length; boundaries need the text itself. Kept apart so a
// span with both problems reports the structural one, which is the mistake the
// caller can see without looking at the encoding.
SpanCheck checkStructure(const std::vector<SentenceSpanIn>& spans, int64_t utf16Length) {
  for (size_t i = 0; i < spans.size(); i++) {
    const SentenceSpanIn& span = spans[i];
    if (span.start > span.end) return fail(SpanCheckError::Reversed, i);
    if (span.start == span.end) return fail(SpanCheckError::Empty, i);
    if (span.start < 0 || span.end > utf16Length) return fail(SpanCheckError::OutOfRange, i);
    // Covers both descriptors at once: a `start` that goes backwards also lands
    // before the previous `end`, because the previous span is non-empty.
    if (i > 0 && span.start < spans[i - 1].end) return fail(SpanCheckError::Overlap, i);
  }
  return SpanCheck{};
}

// Single forward walk over the code points, matching the requested offsets as
// they go by. The structural pass guarantees the offsets are non-decreasing, so
// one cursor is enough and no boundary table has to be materialised.
SpanCheck checkBoundaries(const std::vector<SentenceSpanIn>& spans, std::string_view utf8) {
  struct Pending {
    int32_t offset;
    size_t span;
  };
  std::vector<Pending> pending;
  pending.reserve(spans.size() * 2);
  for (size_t i = 0; i < spans.size(); i++) {
    pending.push_back({spans[i].start, i});
    pending.push_back({spans[i].end, i});
  }

  size_t cursor = 0;
  size_t byte = 0;
  int32_t utf16 = 0;
  while (byte < utf8.size()) {
    const unsigned char lead = static_cast<unsigned char>(utf8[byte]);
    const size_t step = lead >= 0xF0 ? 4 : lead >= 0xE0 ? 3 : lead >= 0xC0 ? 2 : 1;
    const int32_t next = utf16 + (step == 4 ? 2 : 1);
    while (cursor < pending.size() && pending[cursor].offset == utf16) cursor++;
    if (cursor < pending.size() && pending[cursor].offset < next) {
      return fail(SpanCheckError::BoundaryInsideCodePoint, pending[cursor].span, pending[cursor].offset);
    }
    byte += step;
    utf16 = next;
  }
  while (cursor < pending.size() && pending[cursor].offset == utf16) cursor++;
  // Anything left is past the end, which checkStructure has already rejected.
  return SpanCheck{};
}

}  // namespace

std::string SpanCheck::detail() const {
  if (error == SpanCheckError::Ok) return {};
  std::string text = "segments[" + std::to_string(index) + "] " + describe(error);
  if (error == SpanCheckError::BoundaryInsideCodePoint) {
    text += " at offset " + std::to_string(offset);
  }
  return text;
}

SpanCheck checkSentenceSpans(const std::vector<SentenceSpanIn>& spans, std::string_view utf8) {
  const int64_t utf16Length = ::nitro::onnx::text::utf16Length(utf8);
  const SpanCheck structure = checkStructure(spans, utf16Length < 0 ? 0 : utf16Length);
  if (structure.error != SpanCheckError::Ok || spans.empty()) return structure;
  return checkBoundaries(spans, utf8);
}

}  // namespace nitro::onnx::text