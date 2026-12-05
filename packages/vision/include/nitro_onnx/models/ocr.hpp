#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "nitro_onnx/core/tensor_view.hpp"
#include "nitro_onnx/models/export.hpp"
#include "nitro_onnx/vision/image_geometry.hpp"

namespace nitro_onnx::models {

// CTC greedy decode for a PaddleOCR recognition head.
//
// The output is [1, T, C] (a batch of one: recognition always runs per crop) or
// [T, C]. C includes the CTC blank; `charset` lists the non-blank classes in
// model order, so C must equal charset.size() + 1. Repeats of the same class are
// collapsed before the blank is removed, which is what makes "a a blank a" read
// as "aa" rather than "a".
struct Recognition {
  std::string text;
  // Mean confidence of the kept time steps. With `softmax` false this is the
  // mean raw maximum, which is only a confidence when the graph already emits
  // probabilities (PaddleOCR exports do).
  float score = 0.0f;
};

// One recognized line plus the region it was actually read from. The recogniser
// clips a box to the image and records that clipped rect, so a caller pairs text
// with the geometry that was sampled rather than with what it passed in.
struct RecognizedLine {
  std::string text;
  float score = 0.0f;
  // xyxy, source pixels.
  vision::BoxF box;
  // 0 or 180, set by the optional per-crop classifier.
  std::int32_t rotation = 0;
};

struct RecognitionOptions {
  // PaddleOCR's layout puts blank at 0. A dictionary that places it elsewhere
  // still maps correctly because the blank is skipped by index, not by position.
  std::int32_t blankIndex = 0;
  // Set when the graph emits logits. Argmax is unchanged; only `score` differs.
  bool softmax = false;
};

// Throws models::Error on a malformed tensor or an out-of-range class id; a
// wrong shape is a model/config mismatch, not something to guess around.
NITRO_ONNX_MODELS_API Recognition decodeCtc(const core::TensorView& output,
                                            const std::vector<std::string>& charset,
                                            const RecognitionOptions& options = {});

}  // namespace nitro_onnx::models
