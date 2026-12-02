#include "NitroOnnxVision.hpp"

#include <NitroModules/ArrayBuffer.hpp>

#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "CodecObject.hpp"
#include "ImageObject.hpp"
#include "PipelineObject.hpp"
#include "VisionConversions.hpp"

#include "nitro_onnx/vision/native_access.hpp"

namespace margelo::nitro::onnx::vision {

std::string NitroOnnxVision::getVersion() {
  // The packages are released together, so the core native API version and this
  // package's version are the same string by construction.
  const char* version = nv::nativeApiVersion();
  return version == nullptr ? std::string() : std::string(version);
}

std::shared_ptr<HybridImageCodecSpec> NitroOnnxVision::createImageCodec() {
  return std::make_shared<CodecObject>();
}

std::shared_ptr<HybridImagePipelineSpec> NitroOnnxVision::createImagePipeline() {
  return std::make_shared<PipelineObject>();
}

std::shared_ptr<HybridImageSpec> NitroOnnxVision::createImage(
    const ImageSpec& spec, const std::shared_ptr<ArrayBuffer>& pixels) {
  const std::int32_t width = toExtent(spec.width, "width");
  const std::int32_t height = toExtent(spec.height, "height");
  const nv::PixelFormat format = toNativePixelFormat(spec.format);
  if (pixels == nullptr) {
    throw std::invalid_argument("createImage: pixels are null");
  }

  nv::ImageBuffer buffer = nv::ImageBuffer::alloc(width, height, format);
  const nv::MutableImageView view = buffer.mutableView();
  const nv::PixelFormatInfo info = nv::describe(format);

  // Packed input, plane by plane, in plane order: the same layout
  // `Image.toArrayBuffer` produces, so a round trip is lossless.
  std::size_t offset = 0;
  for (std::uint8_t plane = 0; plane < info.planeCount; ++plane) {
    const nv::PlaneFormatInfo& planeInfo = info.planes[plane];
    const nv::ImagePlaneT<std::uint8_t>& target = view.planes[plane];
    const std::size_t sampleBytes = nv::bytesPerSample(planeInfo);
    const std::size_t rowBytes = static_cast<std::size_t>(target.width) * sampleBytes;
    for (std::int32_t row = 0; row < target.height; ++row) {
      const std::size_t destination =
          static_cast<std::size_t>(row) * target.rowStride;  // bytes into this plane
      const std::size_t required = destination + rowBytes;
      if (required > target.size || offset + rowBytes > pixels->size()) {
        throw std::invalid_argument("createImage: pixel buffer is too small for " +
                                    std::to_string(width) + "x" + std::to_string(height) +
                                    " in the requested format");
      }
      std::memcpy(target.data + destination, pixels->data() + offset, rowBytes);
      offset += rowBytes;
    }
  }

  return std::make_shared<ImageObject>(std::make_shared<const nv::ImageBuffer>(std::move(buffer)));
}

}  // namespace margelo::nitro::onnx::vision
