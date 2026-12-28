#pragma once

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>

#include "TextErrors.hpp"

namespace nitro::onnx::text {

// Largest integer a double can represent exactly; above this a count cannot be
// cast to `size_t` without rounding or wrap. Aligns the bound used by the other
// object guards (Reranker / KeywordExtractor / DependencyParser).
inline constexpr double kMaxSafeInteger = 9007199254740991.0;

// Cast guard for configuration scalars that arrive as doubles. Reject NaN,
// infinity, fractions and overflow before the bounded integer cast, so a
// degenerate number cannot truncate on the C++ side and slip past an upper
// bound checked only after the cast.
//
// `positive` enforces >= 1; otherwise the value may be 0.
inline std::size_t requireCount(double value, const char* name, bool positive,
                                TextErrorCode code) {
  if (!std::isfinite(value)) {
    throw TextException(code, std::string(name) + " must be a finite number");
  }
  const double lo = positive ? 1.0 : 0.0;
  if (value < lo || value != std::trunc(value) || value > kMaxSafeInteger) {
    throw TextException(code, std::string(name) + (positive
                                                      ? " must be a positive integer"
                                                      : " must be a non-negative integer within range"));
  }
  return static_cast<std::size_t>(value);
}

// Token ids are non-negative int32 vocabulary indices; same finite/integer/
// overflow guard as requireCount but bounded by int32.
inline std::int32_t requireNonNegTokenId(double value, const char* name, TextErrorCode code) {
  if (!std::isfinite(value) || value < 0.0 || value != std::trunc(value) ||
      value > static_cast<double>(std::numeric_limits<std::int32_t>::max())) {
    throw TextException(code, std::string(name) + " must be a non-negative integer token id");
  }
  return static_cast<std::int32_t>(value);
}

}  // namespace nitro::onnx::text
