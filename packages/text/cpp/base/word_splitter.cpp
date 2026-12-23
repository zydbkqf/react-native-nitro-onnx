#include "base/word_splitter.hpp"

#include <utf8proc.h>

#include "base/utf8_offset.hpp"

namespace nitro::onnx::text {

namespace {

struct CodePoint {
  int32_t value = 0;
  size_t byteStart = 0;
  size_t byteEnd = 0;
  int32_t utf16Start = 0;
  int32_t utf16End = 0;
};

bool isWordCodePoint(int32_t cp) {
  const auto category = utf8proc_category(static_cast<utf8proc_int32_t>(cp));
  switch (category) {
    case UTF8PROC_CATEGORY_LU:
    case UTF8PROC_CATEGORY_LL:
    case UTF8PROC_CATEGORY_LT:
    case UTF8PROC_CATEGORY_LM:
    case UTF8PROC_CATEGORY_LO:
    case UTF8PROC_CATEGORY_ND:
    case UTF8PROC_CATEGORY_NL:
    case UTF8PROC_CATEGORY_NO:
    case UTF8PROC_CATEGORY_MN:
    case UTF8PROC_CATEGORY_MC:
    case UTF8PROC_CATEGORY_ME: return true;
    default: return false;
  }
}

bool isLetterOrNumber(int32_t cp) {
  const auto category = utf8proc_category(static_cast<utf8proc_int32_t>(cp));
  return category == UTF8PROC_CATEGORY_LU || category == UTF8PROC_CATEGORY_LL ||
         category == UTF8PROC_CATEGORY_LT || category == UTF8PROC_CATEGORY_LM ||
         category == UTF8PROC_CATEGORY_LO || category == UTF8PROC_CATEGORY_ND ||
         category == UTF8PROC_CATEGORY_NL || category == UTF8PROC_CATEGORY_NO;
}

bool isApostrophe(int32_t cp) { return cp == 0x0027 || cp == 0x2019; }

int32_t utf16Width(int32_t cp) { return cp > 0xFFFF ? 2 : 1; }

}  // namespace

WordSplitResult splitWords(std::string_view utf8) {
  WordSplitResult result;
  std::vector<CodePoint> points;
  points.reserve(utf8.size());

  size_t byte = 0;
  int32_t utf16 = 0;
  while (byte < utf8.size()) {
    utf8proc_int32_t cp = 0;
    const auto read = utf8proc_iterate(
        reinterpret_cast<const utf8proc_uint8_t*>(utf8.data() + byte),
        static_cast<utf8proc_ssize_t>(utf8.size() - byte), &cp);
    if (read < 0) {
      result.status = WordSplitStatus::InvalidUtf8;
      result.errorByte = byte;
      return result;
    }
    const int32_t width = utf16Width(cp);
    if (utf16 > INT32_MAX - width) {
      result.status = WordSplitStatus::OffsetOverflow;
      result.errorByte = byte;
      return result;
    }
    points.push_back(CodePoint{cp, byte, byte + static_cast<size_t>(read), utf16, utf16 + width});
    byte += static_cast<size_t>(read);
    utf16 += width;
  }

  size_t index = 0;
  while (index < points.size()) {
    if (!isLetterOrNumber(points[index].value) && !isWordCodePoint(points[index].value)) {
      ++index;
      continue;
    }
    // A leading combining mark has no base character to attach to; skip it
    // instead of starting a token with a bare mark.
    if (!isLetterOrNumber(points[index].value)) {
      ++index;
      continue;
    }

    const size_t tokenStart = index;
    ++index;
    while (index < points.size()) {
      if (isWordCodePoint(points[index].value)) {
        ++index;
        continue;
      }
      if (isApostrophe(points[index].value) && index + 1 < points.size() &&
          isWordCodePoint(points[index + 1].value) && !isApostrophe(points[index + 1].value)) {
        index += 2;
        continue;
      }
      break;
    }

    const auto& first = points[tokenStart];
    const auto& last = points[index - 1];
    result.tokens.push_back(WordToken{
        std::string(utf8.substr(first.byteStart, last.byteEnd - first.byteStart)), first.utf16Start,
        last.utf16End});
  }
  return result;
}

bool containsWordChar(std::string_view utf8) {
  size_t byte = 0;
  while (byte < utf8.size()) {
    utf8proc_int32_t cp = 0;
    const auto read = utf8proc_iterate(
        reinterpret_cast<const utf8proc_uint8_t*>(utf8.data() + byte),
        static_cast<utf8proc_ssize_t>(utf8.size() - byte), &cp);
    if (read < 0) return false;
    if (isWordCodePoint(cp)) return true;
    byte += static_cast<size_t>(read);
  }
  return false;
}

}  // namespace nitro::onnx::text
