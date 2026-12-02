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

// Unclamped RGB in pixel units. Callers clamp where their output domain needs it
// (the 8-bit path rounds and clamps, the fused path stays in Float32).
NITRO_ONNX_VISION_API void yuvToRgb(float luma, float u, float v, const YuvCoefficients& coefficients,
                                  float rgb[3]);

}  // namespace nitro_onnx::vision::internal
