#pragma once

#include <cstdint>
#include <vector>

#include "nitro_onnx/models/export.hpp"
#include "nitro_onnx/vision/image_geometry.hpp"

namespace nitro_onnx::models {

// One deck output: the box the crop came from and the vector it produced.
//
// The box is kept because a caller that draws a face overlay needs the geometry
// once the vector has been consumed, and because two faces with the same vector
// but different boxes are still two faces. Normalization is an engine option and
// is already applied by the time the values get here, so nothing in this struct
// says whether the vector is unit length.
struct FaceEmbedding {
  std::int32_t classId = -1;
  float score = 0.0f;
  vision::BoxF box;
  std::vector<float> embedding;
};

}  // namespace nitro_onnx::models
