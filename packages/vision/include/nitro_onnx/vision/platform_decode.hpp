#pragma once

#include <cstddef>
#include <cstdint>

#include "nitro_onnx/vision/decode.hpp"
#include "nitro_onnx/vision/export.hpp"
#include "nitro_onnx/vision/image_buffer.hpp"

namespace nitro_onnx::vision {

// True when this platform can decode an image the vendored codecs do not handle
// (HEIC), or when the build has no vendored codecs at all and the platform is the
// only decoder. Availability is resolved at runtime, so an Android device below
// API 30 reports false instead of failing to link.
NITRO_ONNX_VISION_API bool platformDecodeAvailable() noexcept;

// Decodes one still image through the platform codec. Both platform codecs
// produce straight RGBA8888 internally; targetFormat is then reached in one
// native pass, and Orientation::Ignore skips the EXIF transform instead of
// returning the rotated extent. scaleDenomHint is JPEG-specific and has no
// platform equivalent, so a value other than 1 is rejected rather than
// silently ignored.
// Throws Error::UnsupportedOperation when the platform cannot decode this
// container.
NITRO_ONNX_VISION_API ImageBuffer decodePlatform(const std::uint8_t* bytes, std::size_t size,
                                                 const DecodeOptions& options);

}  // namespace nitro_onnx::vision
