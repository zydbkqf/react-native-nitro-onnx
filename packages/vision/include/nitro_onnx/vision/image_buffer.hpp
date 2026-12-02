#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include "nitro_onnx/vision/export.hpp"
#include "nitro_onnx/vision/image_view.hpp"
#include "nitro_onnx/vision/pixel_format.hpp"

namespace nitro_onnx::vision {

// Owns the pixel memory it hands out. Move-only: a buffer is a resource, and
// two handles to the same pixels invite a lifetime bug the type system can
// prevent. Shared access goes through ImageView, which borrows.
//
// Lifetime is carried by shared_ptr<void> with a custom deleter rather than a
// pair of function pointers: CVPixelBufferRetain/Release, AHardwareBuffer and a
// JavaScript ArrayBuffer reference all fit into one lambda, so `adopt` has a
// single shape for every platform.
class NITRO_ONNX_VISION_API ImageBuffer {
public:
  // Empty buffer. width()/height() are 0 and view() is a null view.
  ImageBuffer() noexcept = default;

  ImageBuffer(ImageBuffer&& other) noexcept = default;
  ImageBuffer& operator=(ImageBuffer&& other) noexcept = default;

  ImageBuffer(const ImageBuffer&) = delete;
  ImageBuffer& operator=(const ImageBuffer&) = delete;

  ~ImageBuffer() = default;

  // Allocates every plane in one block. Per-plane rowStride is
  // alignUp(planeWidth * bytesPerSample, alignment), so stride is not
  // width * bpp even for tightly packed formats: the test data has padding
  // from day one instead of waiting for a real camera to prove it.
  //
  // Throws InvalidArgument for a non-positive extent, UnsupportedFormat for an
  // unknown format or a non power-of-two alignment, OutOfMemory when the total
  // size overflows size_t.
  static ImageBuffer alloc(std::int32_t width, std::int32_t height, PixelFormat format,
                           std::size_t alignment = 64);

  // Multi-plane entry: CVPixelBuffer, AHardwareBuffer, YUV_420_888 where the
  // planes live in different allocations with different lifetimes.
  //
  // Every plane is validated; an empty owner is rejected, because adopt with no
  // owner would be a plain view with no lifetime protection wearing the name.
  static ImageBuffer adopt(const ImageView& view, std::shared_ptr<void> owner);

  // Single contiguous block shorthand; builds the view and defers to the
  // overload above, so validation and ownership rules are identical.
  static ImageBuffer adopt(void* data, std::size_t bytes, std::int32_t width,
                           std::int32_t height, PixelFormat format,
                           std::shared_ptr<void> owner);

  // Read-only view. A const buffer can only produce const pointers.
  ImageView view() const noexcept;

  // Writable view, by value. Only a non-const buffer hands this out.
  MutableImageView mutableView() noexcept;

  bool empty() const noexcept;
  std::int32_t width() const noexcept;
  std::int32_t height() const noexcept;
  PixelFormat format() const noexcept;

private:
  ImageBuffer(std::shared_ptr<void> owner, MutableImageView view) noexcept;

  std::shared_ptr<void> owner_;
  MutableImageView view_;
};

}  // namespace nitro_onnx::vision
