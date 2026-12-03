#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "ImageObject.hpp"
#include "nitro_onnx/vision/image_buffer.hpp"

namespace margelo::nitro::onnx::vision {

// The package has one decode policy: platform decoder first (ImageIO /
// BitmapFactory, including HEIC), vendored codecs as the fallback for hosts
// without one. Every caller that accepts encoded bytes goes through here so a
// detector, an OCR recognizer and `OnnxVision.decode` cannot disagree on
// orientation or format.
nitro_onnx::vision::ImageBuffer decodeImageBytes(const std::vector<std::uint8_t>& bytes);

// Wraps the pixels in the JS-facing handle without copying.
std::shared_ptr<ImageObject> imageFromBytes(const std::vector<std::uint8_t>& bytes);

}  // namespace margelo::nitro::onnx::vision
