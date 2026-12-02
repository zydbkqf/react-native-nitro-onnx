#pragma once

#include <cstdint>
#include <string>

#include "nitro_onnx/models/export.hpp"
#include "nitro_onnx/vision/preprocess.hpp"

namespace nitro_onnx::models {

// What a model wants an image to look like before it is fed to it. This is the
// task layer's only statement about pixels: model-specific knowledge (which
// size, which letterbox, which normalisation) lives here, and Vision is told the
// answer through the options it already understands.
//
// Deliberately not a TensorSpec: the shape follows from width, height and
// layout, and a second hand-written shape would be one more place to disagree
// with the plan. `preprocessOptionsOf()` derives it.
struct ModelPreprocess {
  std::int32_t width = 0;
  std::int32_t height = 0;

  // Fit is the detection default (letterbox keeps the aspect ratio); a
  // classifier usually wants Stretch or an explicit crop.
  vision::ResizeMode resizeMode = vision::ResizeMode::Fit;
  vision::Interpolation interpolation = vision::Interpolation::Bilinear;
  vision::TensorLayout layout = vision::TensorLayout::NCHW;

  // Grey level written into the letterbox bars, in source pixel space, before
  // normalisation. 114 is what the Ultralytics training pipeline pads with; a
  // plan that pads 0 shifts every border activation instead of erroring.
  //
  // Not yet representable: PreprocessOptions has no pad value until P3-1 lands,
  // and preprocessOptionsOf() rejects anything but 0 rather than silently
  // producing different pixels from what this struct says.
  std::int32_t padValue = 114;

  // In the post-scale domain, see NormalizeOptions. Empty mean/std means the
  // model only wants x/255 (YOLO), which is what Vision's default scale does.
  vision::NormalizeOptions normalize;
};

// Straight translation into the plan options, with the fields a model layer has
// no business setting (output format, alpha handling, YUV matrix) left at
// Vision's defaults. Throws InvalidArgument when the struct describes something
// Vision cannot express yet.
NITRO_ONNX_MODELS_API vision::PreprocessOptions preprocessOptionsOf(const ModelPreprocess& spec);

// One readable line: target extent, resize mode, pad value, layout, normalisation.
// The first thing to look at when a model's numbers disagree with the training
// pipeline, the same way ImageGeometry::describe() is for geometry.
NITRO_ONNX_MODELS_API std::string describe(const ModelPreprocess& spec);

}  // namespace nitro_onnx::models
