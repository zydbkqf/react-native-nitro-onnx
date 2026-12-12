#pragma once

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "TextErrors.hpp"
#include "base/utf8_offset.hpp"

namespace nitro::onnx::text {

// TokenIdBatch arrives as number[][]; ids are int32 and the optional mask is
// 0/1. Validation is strict because a silently floored id indexes the wrong row
// of the embedding table, which is impossible to debug from the output alone.
inline std::vector<std::vector<std::int32_t>> idRowsFromSpec(const std::vector<std::vector<double>>& rows) {
  std::vector<std::vector<std::int32_t>> out;
  out.reserve(rows.size());
  for (const auto& row : rows) {
    std::vector<std::int32_t> converted;
    converted.reserve(row.size());
    for (double value : row) {
      if (!std::isfinite(value) || value < 0.0 || value > static_cast<double>(std::numeric_limits<std::int32_t>::max()) ||
          value != std::trunc(value)) {
        throw TextException(TextErrorCode::InvalidInput, "ids must be non-negative integers");
      }
      converted.push_back(static_cast<std::int32_t>(value));
    }
    out.push_back(std::move(converted));
  }
  return out;
}

inline std::vector<std::vector<std::uint8_t>> maskRowsFromSpec(const std::vector<std::vector<double>>& rows) {
  std::vector<std::vector<std::uint8_t>> out;
  out.reserve(rows.size());
  for (const auto& row : rows) {
    std::vector<std::uint8_t> converted;
    converted.reserve(row.size());
    for (double value : row) {
      if (!(value == 0.0 || value == 1.0)) {
        throw TextException(TextErrorCode::InvalidInput, "attentionMask entries must be 0 or 1");
      }
      converted.push_back(static_cast<std::uint8_t>(value));
    }
    out.push_back(std::move(converted));
  }
  return out;
}

inline std::vector<std::vector<std::int32_t>> wordIdRowsFromSpec(const std::vector<std::vector<double>>& rows) {
  std::vector<std::vector<std::int32_t>> out;
  out.reserve(rows.size());
  for (const auto& row : rows) {
    std::vector<std::int32_t> converted;
    converted.reserve(row.size());
    for (double value : row) {
      if (!std::isfinite(value) || value < -1.0 ||
          value > static_cast<double>(std::numeric_limits<std::int32_t>::max()) || value != std::trunc(value)) {
        throw TextException(TextErrorCode::InvalidInput,
                            "wordIds must be integers, -1 meaning no word, otherwise numbered from 0");
      }
      converted.push_back(static_cast<std::int32_t>(value));
    }
    out.push_back(std::move(converted));
  }
  return out;
}

// `offsets` travels as an int32 ArrayBuffer shaped [rows, columns, 2]: UTF-16
// code units against the original string, the same unit `EntityResult.start`
// uses. A padding position has no span and must be skipped via wordIds / mask,
// so every pair has to be a real range.
inline std::vector<std::vector<Utf16Span>> offsetRowsFromBuffer(const void* data, size_t bytes, size_t rows,
                                                                size_t columns) {
  if (data == nullptr) {
    throw TextException(TextErrorCode::InvalidInput, "offsets buffer is empty");
  }
  if (bytes != rows * columns * 2 * sizeof(std::int32_t)) {
    throw TextException(TextErrorCode::InvalidInput,
                        "offsets must be an int32 buffer shaped [rows, columns, 2]");
  }
  const std::int32_t* pairs = static_cast<const std::int32_t*>(data);
  std::vector<std::vector<Utf16Span>> out;
  out.reserve(rows);
  for (size_t row = 0; row < rows; ++row) {
    std::vector<Utf16Span> spans;
    spans.reserve(columns);
    for (size_t column = 0; column < columns; ++column) {
      const size_t index = (row * columns + column) * 2;
      Utf16Span span{pairs[index], pairs[index + 1]};
      if (span.start < 0 || span.end < span.start) {
        throw TextException(TextErrorCode::InvalidInput, "offsets entries must be increasing ranges");
      }
      spans.push_back(span);
    }
    out.push_back(std::move(spans));
  }
  return out;
}

}  // namespace nitro::onnx::text
