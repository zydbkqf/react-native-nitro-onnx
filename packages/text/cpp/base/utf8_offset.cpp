#include "utf8_offset.hpp"

#include <algorithm>
#include <limits>

#include <utf8proc.h>

namespace nitro::onnx::text {
namespace {

constexpr size_t kNoStart = static_cast<size_t>(-1);

/** Expected sequence length from a lead byte; 0 means "invalid lead byte". */
int sequenceLength(unsigned char lead) {
  if (lead < 0x80) return 1;
  if (lead < 0xC2) return 0;  // continuation byte or overlong 2-byte lead
  if (lead < 0xE0) return 2;
  if (lead < 0xF0) return 3;
  if (lead < 0xF5) return 4;
  return 0;
}

OffsetMapStatus validateAt(std::string_view utf8, size_t pos, int len, size_t* errorByte) {
  const auto lead = static_cast<unsigned char>(utf8[pos]);
  if (pos + static_cast<size_t>(len) > utf8.size()) {
    *errorByte = pos;
    return OffsetMapStatus::InvalidUtf8;
  }
  for (int i = 1; i < len; ++i) {
    if ((static_cast<unsigned char>(utf8[pos + i]) & 0xC0) != 0x80) {
      *errorByte = pos;
      return OffsetMapStatus::InvalidUtf8;
    }
  }
  // Overlong / out-of-range / surrogate checks the continuation bytes cannot catch.
  if (len == 3) {
    const auto b1 = static_cast<unsigned char>(utf8[pos + 1]);
    if (lead == 0xE0 && b1 < 0xA0) {  // overlong
      *errorByte = pos;
      return OffsetMapStatus::InvalidUtf8;
    }
    if (lead == 0xED && b1 >= 0xA0) {  // UTF-8 encoded surrogate
      *errorByte = pos;
      return OffsetMapStatus::InvalidUtf8;
    }
  }
  if (len == 4) {
    const auto b1 = static_cast<unsigned char>(utf8[pos + 1]);
    if (lead == 0xF0 && b1 < 0x90) {  // overlong
      *errorByte = pos;
      return OffsetMapStatus::InvalidUtf8;
    }
    if (lead == 0xF4 && b1 >= 0x90) {  // > U+10FFFF
      *errorByte = pos;
      return OffsetMapStatus::InvalidUtf8;
    }
  }
  return OffsetMapStatus::Ok;
}

}  // namespace

OffsetMapStatus validateUtf8(std::string_view utf8, size_t* errorByte) {
  size_t local = 0;
  size_t* out = errorByte ? errorByte : &local;
  for (size_t pos = 0; pos < utf8.size();) {
    const int len = sequenceLength(static_cast<unsigned char>(utf8[pos]));
    if (len == 0) {
      *out = pos;
      return OffsetMapStatus::InvalidUtf8;
    }
    const auto status = validateAt(utf8, pos, len, out);
    if (status != OffsetMapStatus::Ok) return status;
    pos += static_cast<size_t>(len);
  }
  *out = utf8.size();
  return OffsetMapStatus::Ok;
}

int64_t utf16Length(std::string_view utf8) {
  if (validateUtf8(utf8) != OffsetMapStatus::Ok) return -1;
  int64_t units = 0;
  for (size_t pos = 0; pos < utf8.size();) {
    const int len = sequenceLength(static_cast<unsigned char>(utf8[pos]));
    units += (len == 4) ? 2 : 1;
    pos += static_cast<size_t>(len);
  }
  return units;
}

OffsetMapResult mapUtf8SpansToUtf16(std::string_view utf8,
                                    const std::vector<ByteSpan>& spans,
                                    bool keepSentinel) {
  OffsetMapResult result;
  result.spans.reserve(spans.size());

  size_t badByte = 0;
  result.status = validateUtf8(utf8, &badByte);
  result.errorByte = badByte;
  if (result.status != OffsetMapStatus::Ok) return result;

  // Validate ranges and collect every boundary we must resolve. Starts and ends
  // must each be non-decreasing; a start may still sit inside the previous span
  // because byte-level BPE merges nest their parts.
  std::vector<size_t> bounds;
  bounds.reserve(spans.size() * 2);
  size_t prevStart = 0;
  size_t prevEnd = 0;
  for (const ByteSpan& span : spans) {
    if (span.start > span.end || span.start > utf8.size() || span.end > utf8.size()) {
      result.status = OffsetMapStatus::InvalidSpan;
      result.errorByte = span.start;
      return result;
    }
    if (span.start == span.end) continue;
    if (span.start < prevStart || span.end < prevEnd) {
      result.status = OffsetMapStatus::InvalidSpan;
      result.errorByte = span.start;
      return result;
    }
    prevStart = span.start;
    prevEnd = span.end;
    bounds.push_back(span.start);
    bounds.push_back(span.end);
  }
  std::sort(bounds.begin(), bounds.end());
  bounds.erase(std::unique(bounds.begin(), bounds.end()), bounds.end());

  // One pass over the text resolves all boundaries, in order.
  std::vector<int32_t> unitsAt(bounds.size(), 0);
  size_t pos = 0;
  int64_t units = 0;
  for (size_t bi = 0; bi < bounds.size(); ++bi) {
    const size_t target = bounds[bi];
    while (pos < target) {
      const int len = sequenceLength(static_cast<unsigned char>(utf8[pos]));
      if (pos + static_cast<size_t>(len) > target) {
        result.status = OffsetMapStatus::BoundaryInsideCodePoint;
        result.errorByte = target;
        return result;
      }
      units += (len == 4) ? 2 : 1;
      pos += static_cast<size_t>(len);
    }
    if (units > std::numeric_limits<int32_t>::max()) {
      result.status = OffsetMapStatus::InvalidSpan;
      result.errorByte = target;
      return result;
    }
    unitsAt[bi] = static_cast<int32_t>(units);
  }

  auto unitOf = [&](size_t bytePos) {
    const auto it = std::lower_bound(bounds.begin(), bounds.end(), bytePos);
    const size_t idx = static_cast<size_t>(it - bounds.begin());
    return unitsAt[idx];
  };

  for (const ByteSpan& span : spans) {
    if (span.start == span.end) {
      const int32_t at = keepSentinel ? -1 : 0;
      result.spans.push_back(keepSentinel ? Utf16Span{-1, -1} : Utf16Span{at, at});
      continue;
    }
    result.spans.push_back(Utf16Span{unitOf(span.start), unitOf(span.end)});
  }
  return result;
}

Utf16ByteIndex::Utf16ByteIndex(std::string_view utf8) : utf8_(utf8) {
  // Walk every code point once, recording the byte offset of each UTF-16 unit.
  // A 4-byte sequence fills two units, so its end offset is pushed twice and no
  // byte index exists inside a surrogate pair.
  bytes_.reserve(utf8.size() + 1);
  bytes_.push_back(0);
  for (size_t i = 0; i < utf8.size();) {
    const unsigned char b = static_cast<unsigned char>(utf8[i]);
    const size_t step = b < 0x80 ? 1 : (b < 0xE0 ? 2 : (b < 0xF0 ? 3 : 4));
    i = std::min(i + step, utf8.size());
    bytes_.push_back(i);
    if (step == 4) bytes_.push_back(i);
  }
}

std::string_view Utf16ByteIndex::slice(int32_t start, int32_t end) const {
  if (start < 0) start = 0;
  const size_t totalUnits = bytes_.size() - 1;
  const size_t begin = std::min<size_t>(static_cast<size_t>(start), totalUnits);
  const size_t finish =
      end <= start ? begin : std::min<size_t>(static_cast<size_t>(end), totalUnits);
  // An empty range still points into the text: a default-constructed view has a
  // null data(), and callers do feed data()/size() to std::string::append.
  return utf8_.substr(bytes_[begin], bytes_[finish] - bytes_[begin]);
}

std::string utf8SliceUtf16(std::string_view utf8, int32_t start, int32_t end) {
  return std::string(Utf16ByteIndex(utf8).slice(start, end));
}

bool isBlankText(std::string_view utf8) {
  size_t byte = 0;
  while (byte < utf8.size()) {
    utf8proc_int32_t cp = 0;
    const auto read = utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t*>(utf8.data() + byte),
                                       static_cast<utf8proc_ssize_t>(utf8.size() - byte), &cp);
    if (read <= 0) return false;
    byte += static_cast<size_t>(read);
    if (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\f' || cp == '\v') {
      continue;
    }
    const auto category = utf8proc_category(cp);
    if (category != UTF8PROC_CATEGORY_ZS && category != UTF8PROC_CATEGORY_ZL &&
        category != UTF8PROC_CATEGORY_ZP) {
      return false;
    }
  }
  return true;
}

}  // namespace nitro::onnx::text
