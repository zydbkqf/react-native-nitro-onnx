#pragma once

#include <cstddef>
#include <cstdint>

#include "nitro_onnx/vision/export.hpp"
#include "nitro_onnx/vision/image_buffer.hpp"
#include "nitro_onnx/vision/pixel_format.hpp"

namespace nitro_onnx::vision {

enum class ImageContainer : std::uint8_t {
  Unknown = 0,
  Jpeg,
  Png,
  Webp,
  // Identified but not decoded here: HEVC has no permissively licensed
  // implementation, so HEIC goes through ImageIO / ImageDecoder in the
  // integration layer and comes back as an ImageBuffer via adopt().
  Heic,
};

// EXIF orientation handling belongs to the decoder so that every downstream
// consumer sees one coordinate system. Apply means the returned buffer's extent
// is already the rotated one; Ignore keeps the raw layout and leaves the
// mismatch to the caller.
enum class Orientation : std::uint8_t { Apply, Ignore };

struct DecodeOptions {
  // P1 decodes straight (non-premultiplied) alpha only.
  PixelFormat targetFormat = PixelFormat::RGBA8888;
  Orientation orientation = Orientation::Apply;

  // JPEG only: DCT scaling 1/1, 1/2, 1/4, 1/8. Anything else is rejected
  // rather than silently ignored, because a smaller-than-requested image would
  // invalidate a compiled plan.
  std::uint8_t scaleDenomHint = 1;

  // Hard caps checked before any pixel allocation, so a decoded image's memory
  // cost is never entirely dictated by the input file. Defaults comfortably fit
  // a 16 MP photo at four channels (16.7 MP would still pass 16384x16384).
  //
  // EXIF orientation needs a rotated copy, so peak transient use is up to twice
  // maxDecodedBytes. Rejecting is deliberate: a 1 GB "JPEG" is a decompression
  // bomb far more often than it is a photograph.
  std::int32_t maxWidth = 16384;
  std::int32_t maxHeight = 16384;
  std::size_t maxDecodedBytes = 256u * 1024u * 1024u;
};

NITRO_ONNX_VISION_API ImageContainer identify(const std::uint8_t* bytes,
                                              std::size_t size) noexcept;

// Decodes one still image. Throws Error: DecodeFailed when the container parses
// but pixels cannot be produced, UnsupportedOperation for a container this build
// does not decode itself (HEIC), UnsupportedFormat for a container or target
// format P1 does not handle. Returns straight alpha, never premultiplied.
NITRO_ONNX_VISION_API ImageBuffer decode(const std::uint8_t* bytes, std::size_t size,
                                         const DecodeOptions& options);

}  // namespace nitro_onnx::vision
