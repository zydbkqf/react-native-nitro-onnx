#pragma once

#include <memory>

#include <nitrogen/generated/shared/c++/HybridImageSpec.hpp>

#include "nitro_onnx/vision/image_buffer.hpp"
#include "nitro_onnx/vision/native_access.hpp"

namespace margelo::nitro::onnx::vision {

// The `Image` object: a decoded or adopted frame, and the only owner of its
// pixels on the JS side.
//
// The pixels never enter JavaScript unless `toArrayBuffer` is called, which
// matches the spec's rule that JS only materialises them on request.
class ImageObject final : public HybridImageSpec {
 public:
  explicit ImageObject(std::shared_ptr<const nitro_onnx::vision::ImageBuffer> buffer);

  double getWidth() override;
  double getHeight() override;
  PixelFormat getFormat() override;
  double getPlaneCount() override;
  std::shared_ptr<ArrayBuffer> toArrayBuffer() override;

  // By value: ImageBuffer::view() builds a cheap value type each call, and a
  // stored view would dangle if the buffer were ever replaced.
  nitro_onnx::vision::ImageView view() const noexcept;

  // Native handle over the same pixels, for a package that orchestrates
  // preprocessing without a second JS round trip. `Native` hosting is honest
  // here: this package allocated the buffer, so any thread may read it.
  std::shared_ptr<nitro_onnx::vision::NativeImage> nativeImage() const;

 private:
  std::shared_ptr<const nitro_onnx::vision::ImageBuffer> buffer_;
  // Built with the buffer, not lazily: two JS tasks may borrow the same handle
  // concurrently, and a lazily assigned member would be a data race.
  std::shared_ptr<nitro_onnx::vision::NativeImage> native_;
};

}  // namespace margelo::nitro::onnx::vision
