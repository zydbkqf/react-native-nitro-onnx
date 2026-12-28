#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "nitro_onnx/vision/vision_resource.hpp"

namespace margelo::nitro::onnx::vision {

// One read policy for model files and image files: a byte sequence or a path,
// never a half-read stream. A zero-byte image is a caller bug, not a frame.
// A leading-'/' path is read from the filesystem; a relative name resolves
// against the app bundle (iOS main bundle / Android assets).
inline std::vector<std::uint8_t> readFileBytes(const std::string& path) {
  return nitro_onnx::vision::platform::readAppResource(path);
}

}  // namespace margelo::nitro::onnx::vision
