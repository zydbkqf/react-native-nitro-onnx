#pragma once

#include <array>
#include <cstdint>

#include "nitro_onnx/vision/image_view.hpp"
#include "nitro_onnx/vision/preprocess.hpp"
#include "nitro_onnx/vision/tensor_buffer.hpp"

namespace nitro_onnx::vision::internal {

// Single-pass production kernel: samples the packed source, maps channels,
// normalises and writes Float32 in one traversal. There is no intermediate
// 8-bit image and no second pass, which is the whole point of P2-C1.
//
// Only packed single-plane sources are eligible; subsampled sources, alpha
// conversion and luma derivation stay on the existing path until their fused
// form is defined (P2-C2).
struct FusedSpec {
  PixelFormat sourceFormat = PixelFormat::Unknown;
  std::int32_t sourceChannels = 3;              // stored components per source pixel
  std::int32_t channelMap[4] = {0, 1, 2, 3};    // tensor channel c <- stored component
  std::int32_t outputChannels = 3;

  BoxF roi{};                                   // source pixels, edge semantics
  ResizeMode mode = ResizeMode::Stretch;
  std::int32_t realizedWidth = 0;
  std::int32_t realizedHeight = 0;
  std::int32_t padLeft = 0;
  std::int32_t padTop = 0;
  std::int32_t cropX0 = 0;
  std::int32_t cropY0 = 0;
  std::int32_t outputWidth = 0;
  std::int32_t outputHeight = 0;

  Interpolation interpolation = Interpolation::Bilinear;
  TensorLayout layout = TensorLayout::NCHW;

  bool normalise = false;
  float scale = 1.0f / 255.0f;
  std::array<float, 4> mean{0.0f, 0.0f, 0.0f, 0.0f};
  std::array<float, 4> stddev{1.0f, 1.0f, 1.0f, 1.0f};
};

// dst must be Float32 with 1 x C x H x W (NCHW) or 1 x H x W x C (NHWC).
// Padding pixels carry the plan's letterbox value (0 in pixel space, so
// normalised they are -mean/std, not 0), which is what the two-stage path
// produced and what detection post-processing expects.
NITRO_ONNX_VISION_API void applyFused(const ImageView& src, const FusedSpec& spec,
                                      TensorBuffer& dst);

}  // namespace nitro_onnx::vision::internal
