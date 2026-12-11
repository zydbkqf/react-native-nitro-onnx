#include "base/sentence_spans.hpp"

namespace nitro::onnx::text {
namespace {

const char* describe(SpanCheckError error) {
  switch (error) {
    case SpanCheckError::Reversed: return "ends before it starts";
    case SpanCheckError::Empty: return "is empty";
    case SpanCheckError::OutOfRange: return "is outside the text";
    case SpanCheckError::Overlap: return "starts before the previous span ends";
    case SpanCheckError::Ok: break;
  }
  return "";
}

}  // namespace

std::string SpanCheck::detail() const {
  if (error == SpanCheckError::Ok) return {};
  return "segments[" + std::to_string(index) + "] " + describe(error);
}

SpanCheck checkSentenceSpans(const std::vector<SentenceSpanIn>& spans, int64_t utf16Length) {
  SpanCheck result;
  for (size_t i = 0; i < spans.size(); i++) {
    const SentenceSpanIn& span = spans[i];
    result.index = i;
    if (span.start > span.end) {
      result.error = SpanCheckError::Reversed;
      return result;
    }
    if (span.start == span.end) {
      result.error = SpanCheckError::Empty;
      return result;
    }
    if (span.start < 0 || span.end > utf16Length) {
      result.error = SpanCheckError::OutOfRange;
      return result;
    }
    // Covers both descriptors at once: `start` that goes backwards also lands
    // before the previous `end`, because the previous span is non-empty.
    if (i > 0 && span.start < spans[i - 1].end) {
      result.error = SpanCheckError::Overlap;
      return result;
    }
  }
  result.index = 0;
  return result;
}

}  // namespace nitro::onnx::text