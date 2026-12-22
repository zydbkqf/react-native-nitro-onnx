#pragma once

#include <cmath>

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

}  // namespace nitro::onnx::tabular::engine
