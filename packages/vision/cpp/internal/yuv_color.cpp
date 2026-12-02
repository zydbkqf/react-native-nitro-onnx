#include "internal/yuv_color.hpp"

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

}  // namespace nitro_onnx::vision::internal
