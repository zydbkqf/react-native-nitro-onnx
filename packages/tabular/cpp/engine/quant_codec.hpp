#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

namespace nitro::onnx::tabular::engine {

// IEEE 754 half-precision (1-5-10) <-> float32 (1-8-23) bit conversions. These
// are plain bit manipulations with no ORT / core dependency, so they can be
// exercised by the host pure-logic tests. Subnormal float inputs that underflow
// half range flush to signed zero; half subnormals are expanded on decode.

// Encodes an IEEE half bit pattern. Non-finite inputs map to half inf / NaN.
inline std::uint16_t floatToHalf(float value) noexcept {
  std::uint32_t f = 0;
  std::memcpy(&f, &value, sizeof(f));

  const std::uint32_t sign = (f >> 16) & 0x8000u;
  const std::uint32_t srcExp = (f >> 23) & 0xFFu;
  const std::uint32_t mant = f & 0x7FFFFFu;

  if (srcExp == 0) {
    // Zero or subnormal float: half range cannot represent it; flush to zero.
    return static_cast<std::uint16_t>(sign);
  }
  if (srcExp == 0xFFu) {
    // Infinity or NaN.
    return static_cast<std::uint16_t>(sign | 0x7C00u | (mant != 0 ? 0x200u : 0u));
  }

  std::int32_t exp = static_cast<std::int32_t>(srcExp) - 127 + 15;
  if (exp <= 0) {
    // Underflow to half subnormal / zero; flush to signed zero for this slice.
    return static_cast<std::uint16_t>(sign);
  }
  if (exp >= 31) {
    return static_cast<std::uint16_t>(sign | 0x7C00u);
  }

  // Round to nearest even.
  std::uint32_t halfMant = mant >> 13;
  const std::uint32_t rem = mant & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (halfMant & 1u))) {
    ++halfMant;
  }
  if (halfMant == 0x400u) {
    halfMant = 0;
    ++exp;
  }
  if (exp >= 31) {
    return static_cast<std::uint16_t>(sign | 0x7C00u);
  }
  return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp) << 10) | halfMant);
}

// Decodes an IEEE half bit pattern to float32.
inline float halfToFloat(std::uint16_t half) noexcept {
  const std::uint32_t sign = static_cast<std::uint32_t>(half & 0x8000u) << 16;
  const std::uint32_t exp = (half >> 10) & 0x1Fu;
  const std::uint32_t mant = half & 0x3FFu;

  std::uint32_t f = 0;
  if (exp == 0) {
    if (mant == 0) {
      f = sign;
    } else {
      // Normalize a half subnormal.
      std::uint32_t m = mant;
      std::int32_t e = -1;
      while ((m & 0x400u) == 0) {
        m <<= 1;
        --e;
      }
      m &= 0x3FFu;
      const std::uint32_t newExp = static_cast<std::uint32_t>(127 + e);
      f = sign | (newExp << 23) | (m << 13);
    }
  } else if (exp == 0x1Fu) {
    f = sign | 0x7F800000u | (mant != 0 ? 0x40000000u : 0u);
  } else {
    f = sign | ((exp - 15 + 127) << 23) | (mant << 13);
  }

  float out = 0.0f;
  std::memcpy(&out, &f, sizeof(out));
  return out;
}

// Symmetric/asymmetric quantization to an integer code in [qmin, qmax].
// `scale` must be positive (validated by the contract layer); the value is
// rounded and clamped to the dtype range.
inline std::int32_t quantizeInt(double value, double scale, double zeroPoint,
                                int qmin, int qmax) noexcept {
  double q = std::round(value / scale + zeroPoint);
  if (q < static_cast<double>(qmin)) q = qmin;
  if (q > static_cast<double>(qmax)) q = qmax;
  return static_cast<std::int32_t>(q);
}

// Dequantizes an integer code back to float: x = scale * (q - zeroPoint).
inline double dequantizeInt(std::int32_t code, double scale, double zeroPoint) noexcept {
  return scale * (static_cast<double>(code) - zeroPoint);
}

}  // namespace nitro::onnx::tabular::engine
