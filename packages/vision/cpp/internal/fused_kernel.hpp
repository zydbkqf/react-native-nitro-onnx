#pragma once

#include <array>
#include <cstdint>

#include "internal/yuv_color.hpp"
#include "nitro_onnx/vision/image_view.hpp"
#include "nitro_onnx/vision/preprocess.hpp"
#include "nitro_onnx/vision/tensor_buffer.hpp"

namespace nitro_onnx::vision::internal {

// Single-pass production kernel: samples the packed source, maps channels,
// normalises and writes Float32 in one traversal. There is no intermediate
// 8-bit image and no second pass, which is the whole point of P2-C1.
//
// Packed single-plane sources run the plain sample path (P2-C1). Subsampled
// sources take the same loop with a YUV tail: luma is sampled at the output
// coordinate and chroma at the sited chroma coordinate, so the full-resolution
// RGB intermediate of the two-stage path never exists (P2-C2). Alpha
// conversion and luma derivation still stay on the existing path.
struct FusedSpec {
  PixelFormat sourceFormat = PixelFormat::Unknown;
  std::int32_t sourceChannels = 3;              // stored components per source pixel
  std::int32_t channelMap[4] = {0, 1, 2, 3};    // tensor channel c <- stored component
  std::int32_t outputChannels = 3;

  BoxF roi{};                                   // source pixels, edge semantics
  ResizeMode mode = ResizeMode::Stretch;
  std::int32_t realizedWidth = 0;
  std::int32_t realizedHeight = 0;
  // Letterbox pad level in source pixel space, normalised inside the kernel so
  // each channel gets (padPixel * scale - mean_c) / stddev_c.
  float padPixel = 0.0f;
  std::int32_t padLeft = 0;
  std::int32_t padTop = 0;
  std::int32_t cropX0 = 0;
  std::int32_t cropY0 = 0;
  std::int32_t outputWidth = 0;
  std::int32_t outputHeight = 0;

  Interpolation interpolation = Interpolation::Bilinear;
  TensorLayout layout = TensorLayout::NCHW;

  // Subsampled sources: the three planes and the chroma offsets of §8.3.
  // 4:2:0 always places chroma mid-way between two luma rows, so deltaY is
  // 0.5; deltaX is 0 for left/MPEG-2 siting and 0.5 for centred/JPEG.
  bool yuv = false;
  std::int32_t lumaPlane = 0;
  std::int32_t uPlane = 1;
  std::int32_t vPlane = 2;
  std::int32_t uComponent = 0;
  std::int32_t vComponent = 0;
  float chromaDeltaX = 0.0f;
  float chromaDeltaY = 0.5f;
  YuvCoefficients yuvCoefficients{};

  bool normalise = false;
  float scale = 1.0f / 255.0f;
  std::array<float, 4> mean{0.0f, 0.0f, 0.0f, 0.0f};
  std::array<float, 4> stddev{1.0f, 1.0f, 1.0f, 1.0f};
};

// dst must be Float32 with 1 x C x H x W (NCHW) or 1 x H x W x C (NHWC).
// Padding pixels carry the plan's letterbox value in pixel space, then normalised
// channel by channel: a 114 pad is not the same number in every channel once
// mean and std differ, and writing a literal 0 is what shifted every padded
// detection model's activations.
NITRO_ONNX_VISION_API void applyFused(const ImageView& src, const FusedSpec& spec,
                                      TensorBuffer& dst);

}  // namespace nitro_onnx::vision::internal
