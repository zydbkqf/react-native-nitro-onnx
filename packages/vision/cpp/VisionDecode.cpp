#include "VisionDecode.hpp"

#include <memory>
#include <utility>
#include <vector>

#include "nitro_onnx/vision/decode.hpp"
#include "nitro_onnx/vision/error.hpp"
#include "nitro_onnx/vision/native_access.hpp"
#include "nitro_onnx/vision/platform_decode.hpp"

namespace margelo::nitro::onnx::vision {

namespace nv = nitro_onnx::vision;

nv::ImageBuffer decodeImageBytes(const std::vector<std::uint8_t>& bytes) {
  nv::DecodeOptions options;
  // Platform decoders still produce RGBA; asking for RGB888 there would
  // allocate RGBA and then convert it for no benefit downstream.
  options.targetFormat = nv::PixelFormat::RGBA8888;
  options.orientation = nv::Orientation::Apply;
  if (nv::platformDecodeAvailable()) {
    try {
      return nv::decodePlatform(bytes.data(), bytes.size(), options);
    } catch (const nv::Error& error) {
      if (error.code() != nv::Error::Code::UnsupportedOperation &&
          error.code() != nv::Error::Code::UnsupportedFormat) {
        throw;
      }
    }
  }
  return nv::decode(bytes.data(), bytes.size(), options);
}

std::shared_ptr<ImageObject> imageFromBytes(const std::vector<std::uint8_t>& bytes) {
  auto buffer = std::make_shared<const nv::ImageBuffer>(decodeImageBytes(bytes));
  return std::make_shared<ImageObject>(std::move(buffer));
}

}  // namespace margelo::nitro::onnx::vision
