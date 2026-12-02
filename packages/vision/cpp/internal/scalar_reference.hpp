#pragma once

#include <array>
#include <cstdint>

#include "nitro_onnx/vision/image_view.hpp"
#include "nitro_onnx/vision/preprocess.hpp"
#include "nitro_onnx/vision/tensor_buffer.hpp"

namespace nitro_onnx::vision::internal {

// ---------------------------------------------------------------------------
// This is the canonical scalar reference implementation.
//
// Do not:
// - optimize for performance;
// - add SIMD or platform-specific intrinsics;
// - enable fast-math or FMA contraction;
// - reuse production kernel implementations.
//
// Changes to this file require an explicit correctness-spec review.
//
// It is compiled into its own object library with its own flags, linked only
// into the reference tests, and never enters PreprocessPlan's dispatch. The
// production kernels may evolve; this file changes only when the specification
// itself changes.
// ---------------------------------------------------------------------------

// Chroma siting, expressed in luma pixel-centre coordinates. For 4:2:0 the
// vertical offset is always 0.5 (both MPEG-2 and JPEG place chroma mid-way
// between two luma rows); only the horizontal offset differs:
//   0.0  left-aligned  (MPEG-2 style, chroma column k sits on luma column 2k)
//   0.5  centred       (JPEG style, chroma sits between two luma columns)
enum class ChromaSiting : std::uint8_t { LeftAligned, Centered };

struct ReferenceYuvInfo {
  ColorSpace space = ColorSpace::BT601;
  ColorRange range = ColorRange::Limited;
  ChromaSiting siting = ChromaSiting::Centered;
};

struct ReferenceOptions {
  BoxF roi{};                    // pixel-edge rectangle in source coordinates
  std::int32_t outputWidth = 0;
  std::int32_t outputHeight = 0;
  Interpolation interpolation = Interpolation::Bilinear;
  TensorLayout layout = TensorLayout::NCHW;

  bool normalise = false;
  float scale = 1.0f / 255.0f;   // applied before mean/std, as the plan does
  std::array<float, 3> mean{0.0f, 0.0f, 0.0f};
  std::array<float, 3> stddev{1.0f, 1.0f, 1.0f};

  // Required for I420 / NV12 / NV21 sources; ignored otherwise.
  bool hasYuv = false;
  ReferenceYuvInfo yuv;
};

// Samples the source, converts to RGB, resamples and normalises in one pass,
// writing Float32 in the requested layout. Channels are R, G, B.
//
// Area over a subsampled source is rejected rather than approximated: the
// reference exists to define semantics, and there is no single defensible
// definition for "box average of a 4:2:0 source" until the chroma grid has its
// own area rule.
TensorBuffer referenceToTensor(const ImageView& src, const ReferenceOptions& options);

// The chroma mapping this reference uses, exposed so tests can pin the
// convention without re-deriving it from the sampling code:
//   luma pixel-centre coordinate (x, y)
//   chroma pixel-centre coordinate (x_c, y_c) = ((x - dx) / subX, (y - dy) / subY)
void referenceChromaOffsets(PixelFormat format, ChromaSiting siting, float* dx, float* dy);

}  // namespace nitro_onnx::vision::internal
