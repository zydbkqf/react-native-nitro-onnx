#include "dependency/DependencyAligner.hpp"

#include <utf8proc.h>

#include "base/utf8_offset.hpp"
#include "base/word_splitter.hpp"

namespace nitro::onnx::text {

bool isPurePunctuation(std::string_view utf8) {
  if (utf8.empty()) return false;
  size_t byte = 0;
  while (byte < utf8.size()) {
    utf8proc_int32_t cp = 0;
    const auto read = utf8proc_iterate(
        reinterpret_cast<const utf8proc_uint8_t*>(utf8.data() + byte),
        static_cast<utf8proc_ssize_t>(utf8.size() - byte), &cp);
    if (read < 0) return false;
    const auto category = utf8proc_category(cp);
    if (category != UTF8PROC_CATEGORY_PC && category != UTF8PROC_CATEGORY_PD &&
        category != UTF8PROC_CATEGORY_PS && category != UTF8PROC_CATEGORY_PE &&
        category != UTF8PROC_CATEGORY_PI && category != UTF8PROC_CATEGORY_PF &&
        category != UTF8PROC_CATEGORY_PO) {
      return false;
    }
    byte += static_cast<size_t>(read);
  }
  return true;
}

DependencyAlignResult alignDependencyTokens(std::string_view utf8, const std::vector<SentenceSpan>& spans) {
  DependencyAlignResult result;

  size_t errorByte = 0;
  if (validateUtf8(utf8, &errorByte) != OffsetMapStatus::Ok) {
    result.status = DependencyAlignStatus::InvalidUtf8;
    result.errorByte = errorByte;
    return result;
  }
  const int64_t length = utf16Length(utf8);
  if (length < 0) {
    result.status = DependencyAlignStatus::InvalidUtf8;
    return result;
  }

  const Utf16ByteIndex units(utf8);

  int32_t previousEnd = 0;
  for (const SentenceSpan& span : spans) {
    if (span.start < previousEnd || span.end < span.start || span.end > length) {
      result.status = DependencyAlignStatus::InvalidSpan;
      result.errorByte = 0;
      return result;
    }
    const std::string_view slice = units.slice(span.start, span.end);
    const WordSplitResult words = splitWords(slice);
    if (words.status == WordSplitStatus::InvalidUtf8) {
      result.status = DependencyAlignStatus::InvalidUtf8;
      result.errorByte = 0;
      return result;
    }
    if (words.status == WordSplitStatus::OffsetOverflow) {
      result.status = DependencyAlignStatus::OffsetOverflow;
      return result;
    }

    DependencySentence sentence;
    sentence.start = span.start;
    sentence.end = span.end;
    for (const WordToken& word : words.tokens) {
      if (isPurePunctuation(word.text)) continue;
      DependencyTokenSpan token;
      token.text = word.text;
      token.start = span.start + word.start;
      token.end = span.start + word.end;
      sentence.tokens.push_back(std::move(token));
    }
    previousEnd = span.end;
    if (!sentence.tokens.empty()) {
      result.sentences.push_back(std::move(sentence));
    }
  }
  return result;
}

}  // namespace nitro::onnx::text
