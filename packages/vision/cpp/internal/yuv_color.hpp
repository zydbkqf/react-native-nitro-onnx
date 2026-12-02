#pragma once

#include "nitro_onnx/vision/export.hpp"
#include "nitro_onnx/vision/preprocess.hpp"

namespace nitro_onnx::vision::internal {

// One definition of the YUV->RGB matrix, shared by the two-stage conversion and
// the fused kernel. The oracle in scalar_reference.cpp keeps its own copy on
// purpose: an oracle that borrows production code cannot catch production bugs.
struct YuvCoefficients {
  float uvR;  // R <- V
  float vG;   // G <- V
  float uG;   // G <- U
  float uB;   // B <- U
  bool limited;
};

NITRO_ONNX_VISION_API YuvCoefficients yuvCoefficientsFor(const YuvMatrix& matrix);

// Unclamped RGB in pixel units. Callers clamp where their output domain needs
// it (the 8-bit path rounds and clamps, the fused path stays in Float32).
//
// Inline because the fused kernel calls it once per output pixel: keeping it in
// its own translation unit turned that into a real call plus an array round
// trip, which showed up as measurable time on the YUV path.
inline void yuvToRgb(float luma, float u, float v, const YuvCoefficients& coefficients,
                     float rgb[3]) {
  // 1.164f is the truncated form of 255/219: the exact value shifts luma by
  // 0.09 at the top of the limited range, well under one 8-bit step, and the
  // truncated constant keeps the two paths bit-identical instead of trading
  // that for a rounding difference that no measurement can see.
  const float base = coefficients.limited ? (luma > 16.0f ? luma - 16.0f : 0.0f) * 1.164f : luma;
  const float uOffset = u - 128.0f;
  const float vOffset = v - 128.0f;
  rgb[0] = base + coefficients.uvR * vOffset;
  rgb[1] = base + coefficients.vG * vOffset + coefficients.uG * uOffset;
  rgb[2] = base + coefficients.uB * uOffset;
}

}  // namespace nitro_onnx::vision::internal
