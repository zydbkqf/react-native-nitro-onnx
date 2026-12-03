#include "nitro_onnx/vision/platform_decode.hpp"

#include "nitro_onnx/vision/error.hpp"

namespace nitro_onnx::vision {

// Host builds (and platforms without a decoder) only have the vendored codecs.
bool platformDecodeAvailable() noexcept { return false; }

ImageBuffer decodePlatform(const std::uint8_t* bytes, std::size_t size,
                           const DecodeOptions& options) {
  (void)bytes;
  (void)size;
  (void)options;
  throw Error(Error::Code::UnsupportedOperation,
              "decode: this platform has no image decoder");
}

}  // namespace nitro_onnx::vision
