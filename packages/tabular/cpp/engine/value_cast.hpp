#pragma once

#include <cmath>
#include <cstdint>
#include <limits>

namespace nitro::onnx::tabular::engine {

// Converts a resolved double to the M1 float32 input buffer. A finite double
// can still overflow float32 to Infinity, so the converted value is checked
// for finiteness rather than trusting the source double. Returns false when
// the value must be rejected (non-finite or float32-overflowing); `out` is
// only populated on success.
inline bool tryConvertFloat32(double value, float& out) {
  if (!std::isfinite(value)) return false;
  out = static_cast<float>(value);
  return std::isfinite(out);
}

// Largest double that round-trips exactly to an integer (Number.MAX_SAFE_INTEGER,
// 2^53 - 1). A category id / index outside this range loses precision in the
// double CellValue and must not be narrowed to an int64 silently (§8.1.4).
inline constexpr double kSafeIntegerMax = 9007199254740991.0;

// Converts a resolved double to an int32 index. Rejects non-finite, non-integer
// and out-of-range values; `out` is populated only on success.
inline bool tryConvertInt32(double value, std::int32_t& out) {
  if (!std::isfinite(value)) return false;
  if (value < static_cast<double>(std::numeric_limits<std::int32_t>::min()) ||
      value > static_cast<double>(std::numeric_limits<std::int32_t>::max())) {
    return false;
  }
  if (std::trunc(value) != value) return false;
  out = static_cast<std::int32_t>(value);
  return true;
}

// Converts a resolved double to an int64 index. Beyond the finite / integer
// / int64-range checks, the value must sit inside the double safe-integer
// range; an int64 beyond 2^53 cannot be represented exactly by the JS number
// and is rejected rather than truncated.
inline bool tryConvertInt64(double value, std::int64_t& out) {
  if (!std::isfinite(value)) return false;
  if (value < -kSafeIntegerMax || value > kSafeIntegerMax) return false;
  if (std::trunc(value) != value) return false;
  out = static_cast<std::int64_t>(value);
  return true;
}

}  // namespace nitro::onnx::tabular::engine
