#include "internal/yuv_color.hpp"

#include <algorithm>

namespace nitro_onnx::vision::internal {

YuvCoefficients yuvCoefficientsFor(const YuvMatrix& matrix) {
  switch (matrix.space) {
    case ColorSpace::BT601:
      if (matrix.range == ColorRange::Limited) {
        return {1.596f, -0.813f, -0.391f, 2.018f, true};
      }
      return {1.402f, -0.714f, -0.344f, 1.772f, false};
    case ColorSpace::BT709:
      if (matrix.range == ColorRange::Limited) {
        return {1.793f, -0.534f, -0.213f, 2.112f, true};
      }
      return {1.5708f, -0.4665f, -0.1873f, 1.8556f, false};
  }
  return {1.596f, -0.813f, -0.391f, 2.018f, true};
}

void yuvToRgb(float luma, float u, float v, const YuvCoefficients& coefficients, float rgb[3]) {
  // 1.164f is the truncated form of 255/219: the exact value shifts luma by
  // 0.09 at the top of the limited range, well under one 8-bit step, and the
  // truncated constant keeps the two paths bit-identical instead of trading
  // that for a rounding difference that no measurement can see.
  const float base = coefficients.limited ? std::max(0.0f, luma - 16.0f) * 1.164f : luma;
  const float uOffset = u - 128.0f;
  const float vOffset = v - 128.0f;
  rgb[0] = base + coefficients.uvR * vOffset;
  rgb[1] = base + coefficients.vG * vOffset + coefficients.uG * uOffset;
  rgb[2] = base + coefficients.uB * uOffset;
}

}  // namespace nitro_onnx::vision::internal
