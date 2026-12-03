#include "ImageObject.hpp"

#include <NitroModules/ArrayBuffer.hpp>

#include <cstdint>
#include <cstring>
#include <vector>

#include "VisionConversions.hpp"

namespace margelo::nitro::onnx::vision {

namespace {

// Tight-packed bytes of every plane, in plane order.
std::vector<std::uint8_t> pack(const nv::ImageView& view) {
  std::size_t total = 0;
  for (std::uint8_t plane = 0; plane < view.planeCount; ++plane) {
    const nv::ImagePlaneT<const std::uint8_t>& source = view.planes[plane];
    total += static_cast<std::size_t>(source.width) * source.pixelStride *
             static_cast<std::size_t>(source.height);
  }

  std::vector<std::uint8_t> packed;
  packed.reserve(total);
  for (std::uint8_t plane = 0; plane < view.planeCount; ++plane) {
    const nv::ImagePlaneT<const std::uint8_t>& source = view.planes[plane];
    const std::size_t rowBytes = static_cast<std::size_t>(source.width) * source.pixelStride;
    for (std::int32_t row = 0; row < source.height; ++row) {
      const std::uint8_t* begin = source.data + static_cast<std::size_t>(row) * source.rowStride;
      packed.insert(packed.end(), begin, begin + rowBytes);
    }
  }
  return packed;
}

}  // namespace

ImageObject::ImageObject(std::shared_ptr<const nv::ImageBuffer> buffer)
    : HybridObject(TAG), buffer_(std::move(buffer)) {
  if (buffer_ == nullptr) {
    throw std::invalid_argument("Image: buffer is null");
  }
}

double ImageObject::getWidth() {
  return static_cast<double>(buffer_->view().width);
}

double ImageObject::getHeight() {
  return static_cast<double>(buffer_->view().height);
}

PixelFormat ImageObject::getFormat() {
  return toJsPixelFormat(buffer_->view().format);
}

double ImageObject::getPlaneCount() {
  return static_cast<double>(buffer_->view().planeCount);
}

std::shared_ptr<ArrayBuffer> ImageObject::toArrayBuffer() {
  // One pass out of the aligned buffer, because the spec calls this the non-hot
  // path: a frame loop feeds the Image object to a pipeline instead.
  return ArrayBuffer::move(pack(buffer_->view()));
}

nv::ImageView ImageObject::view() const noexcept {
  return buffer_->view();
}

std::shared_ptr<nv::NativeImage> ImageObject::nativeImage() const {
  if (native_ == nullptr) {
    // Qualified: the member function shares the name with the factory.
    native_ = nitro_onnx::vision::nativeImage(buffer_);
  }
  return native_;
}

}  // namespace margelo::nitro::onnx::vision
