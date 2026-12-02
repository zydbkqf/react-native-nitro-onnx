#include "CodecObject.hpp"

#include <NitroModules/ArrayBuffer.hpp>

#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "ImageObject.hpp"
#include "VisionConversions.hpp"

namespace margelo::nitro::onnx::vision {

namespace {

ImageContainer toJsContainer(nv::ImageContainer container) {
  switch (container) {
    case nv::ImageContainer::Jpeg:
      return ImageContainer::JPEG;
    case nv::ImageContainer::Png:
      return ImageContainer::PNG;
    case nv::ImageContainer::Webp:
      return ImageContainer::WEBP;
    case nv::ImageContainer::Heic:
      return ImageContainer::HEIC;
    case nv::ImageContainer::Unknown:
      return ImageContainer::UNKNOWN;
  }
  return ImageContainer::UNKNOWN;
}

// A JS-owned ArrayBuffer may only be read from the JS thread, so the bytes are
// copied out before the promise hands them to a worker. A compressed frame is a
// few hundred kilobytes; the copy is not the cost here, the decode is.
std::vector<std::uint8_t> stage(const std::shared_ptr<ArrayBuffer>& bytes) {
  if (bytes == nullptr || bytes->size() == 0) {
    throw std::invalid_argument("decode: empty buffer");
  }
  const std::uint8_t* begin = bytes->data();
  return std::vector<std::uint8_t>(begin, begin + bytes->size());
}

}  // namespace

ImageContainer CodecObject::identify(const std::shared_ptr<ArrayBuffer>& bytes) {
  if (bytes == nullptr) {
    throw std::invalid_argument("identify: buffer is null");
  }
  // Sniffing reads a handful of bytes and never allocates, so it stays on the
  // calling thread: a caller asking "is this a JPEG?" wants an answer now.
  return toJsContainer(nv::identify(bytes->data(), bytes->size()));
}

std::shared_ptr<Promise<std::shared_ptr<HybridImageSpec>>> CodecObject::decode(
    const std::shared_ptr<ArrayBuffer>& bytes, const std::optional<DecodeOptions>& options) {
  const std::vector<std::uint8_t> staged = stage(bytes);
  const nv::DecodeOptions native =
      options.has_value() ? toNativeDecodeOptions(*options) : nv::DecodeOptions{};

  return Promise<std::shared_ptr<HybridImageSpec>>::async(
      [staged, native]() -> std::shared_ptr<HybridImageSpec> {
        nv::ImageBuffer decoded = nv::decode(staged.data(), staged.size(), native);
        return std::make_shared<ImageObject>(
            std::make_shared<const nv::ImageBuffer>(std::move(decoded)));
      });
}

}  // namespace margelo::nitro::onnx::vision
