#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "nitro_onnx/core/dtype.hpp"
#include "nitro_onnx/vision/export.hpp"
#include "nitro_onnx/vision/image_buffer.hpp"
#include "nitro_onnx/vision/image_geometry.hpp"
#include "nitro_onnx/vision/image_view.hpp"
#include "nitro_onnx/vision/pixel_format.hpp"
#include "nitro_onnx/vision/tensor_buffer.hpp"

namespace nitro_onnx::vision {

enum class ResizeMode : std::uint8_t { Stretch, Fit, Fill };
enum class Interpolation : std::uint8_t { Nearest, Bilinear, Area };
enum class AlphaAssociation : std::uint8_t { Straight, Premultiplied };
enum class AlphaMode : std::uint8_t { Drop, Keep, Premultiply };
enum class TensorLayout : std::uint8_t { NCHW, NHWC };
enum class CropPolicy : std::uint8_t { Clip, Pad, Reject };
enum class ColorSpace : std::uint8_t { BT601, BT709 };
enum class ColorRange : std::uint8_t { Limited, Full };

// YUV has no defensible default: camera metadata is routinely lost, and a
// guessed matrix shows up as a slight colour shift rather than as an error.
struct YuvMatrix {
  ColorSpace space = ColorSpace::BT601;
  ColorRange range = ColorRange::Limited;
};

// mean/std live in the post-scale domain, i.e. after x * scale. The suffix is
// there to stop [0.485] and [123.67] from being silently interchanged: writing
// the ImageNet pixel mean into meanNormalized produces plausible-looking wrong
// numbers instead of an error.
struct NormalizeOptions {
  std::vector<float> meanNormalized;
  std::vector<float> stdNormalized;
  float scale = 1.0f / 255.0f;
};

struct PreprocessOptions {
  ResizeMode resizeMode = ResizeMode::Stretch;
  std::int32_t outputWidth = 0;
  std::int32_t outputHeight = 0;

  // Source coordinates, pixel-edge semantics. Folded into the geometry, never
  // materialised as an intermediate buffer.
  std::optional<BoxF> crop;

  Interpolation interpolation = Interpolation::Bilinear;
  PixelFormat outputFormat = PixelFormat::RGB888;

  // Grey level written into the letterbox bars, in source pixel space, before
  // normalisation. All colour channels get the same value: that covers the one
  // convention that matters (114, what Ultralytics trains with) without
  // inventing a three-colour pad nobody has asked for.
  //
  // 0 is the old behaviour and the default, so a plan that does not care keeps
  // its pixels. Detection plans should set 114: padding 0 into a model trained
  // on 114 shifts every border activation rather than erroring.
  std::int32_t padValue = 0;

  // Required when the source is subsampled (I420 / NV12 / NV21); compile rejects
  // a subsampled source without it.
  std::optional<YuvMatrix> colorMatrix;

  AlphaAssociation alphaAssociation = AlphaAssociation::Straight;
  AlphaMode alphaMode = AlphaMode::Drop;

  // Empty mean/std means "no normalise": the plan then only resizes.
  NormalizeOptions normalize;

  TensorLayout layout = TensorLayout::NCHW;
};

// Describes two different artefacts, which is why the fields are grouped:
//
//  * the 8-bit image apply() writes - width/height/format/plane*/rowStrides,
//    where rowStrides are byte strides of that interleaved image;
//  * the Float32 tensor applyToTensor() writes - dtype/shape/byteSize, always
//    contiguous with no row padding, so byteSize is exactly
//    shape_product * sizeof(float).
//
// byteSize used to be derived from the image stride, which under-reported by
// 4x for Float32. Keep the two groups apart.
struct ImageOutputSpec {
  std::int32_t width = 0;
  std::int32_t height = 0;
  PixelFormat format = PixelFormat::Unknown;
  std::uint8_t planeCount = 0;
  std::array<std::int32_t, kMaxPlanes> planeWidths{};
  std::array<std::int32_t, kMaxPlanes> planeHeights{};
  std::array<std::size_t, kMaxPlanes> rowStrides{};
  core::DType dtype = core::DType::Float32;
  std::vector<std::int64_t> shape;
  std::size_t byteSize = 0;
};

// The only public preprocessing entry point. Sampling math, the channel map and
// the crop offsets stay in cpp/internal/, so a caller cannot assemble a
// ResampleSpec that disagrees with the geometry.
//
// compile() only plans: it touches no pixels, so the same plan can be compiled
// once and applied concurrently from several threads, each with its own dst.
class NITRO_ONNX_VISION_API PreprocessPlan {
public:
  PreprocessPlan() = default;

  static PreprocessPlan compile(const ImageView& src, const PreprocessOptions& options);

  struct Impl;

  bool valid() const noexcept { return impl_ != nullptr; }
  const ImageGeometry& geometry() const;
  const ImageOutputSpec& output() const;

  // One readable line: input, crop, realized extent, matrix, output format.
  std::string describe() const;

  ImageBuffer apply(const ImageView& src) const;

  // Caller-owned dst: the plan stays stateless and a frame loop stops allocating
  // per frame. dst's extent and format must match output(), otherwise rejected.
  void apply(const ImageView& src, ImageBuffer& dst) const;

  // Fused normalise + layout: y_c = (x_c * scale - mean_c) / std_c. Channels in
  // the tensor follow the output format's storage order, so a BGR888 plan puts
  // blue in channel 0. P1 writes Float32 only.
  TensorBuffer applyToTensor(const ImageView& src) const;
  void applyToTensor(const ImageView& src, TensorBuffer& dst) const;

private:
  // Pixels already in the processing layout: for a subsampled source this is
  // the RGB image produced by the YUV conversion, not the original view.
  void render(const ImageView& processed, const MutableImageView& out) const;

  std::shared_ptr<const Impl> impl_;
};

}  // namespace nitro_onnx::vision
