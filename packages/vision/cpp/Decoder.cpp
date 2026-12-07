#include "nitro_onnx/vision/decode.hpp"

#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>

#include "nitro_onnx/vision/error.hpp"

#if defined(NITRO_ONNX_VISION_HAVE_JPEG)
#include <csetjmp>
#include <jpeglib.h>
#endif

#if defined(NITRO_ONNX_VISION_HAVE_PNG)
#include <csetjmp>
#include <png.h>
#endif

#if defined(NITRO_ONNX_VISION_HAVE_WEBP)
#include <webp/decode.h>
#endif

namespace nitro_onnx::vision {
namespace {

// A tightly packed decode result, owned by plain malloc. It is deliberately not
// an ImageBuffer: the decoders use longjmp for error handling, and a C++ object
// with a destructor would be skipped by the jump and leak.
struct RawImage {
  std::uint8_t* pixels = nullptr;
  std::int32_t width = 0;
  std::int32_t height = 0;
  PixelFormat format = PixelFormat::Unknown;
  int orientation = 1;  // EXIF 1..8

  RawImage() = default;
  RawImage(const RawImage&) = delete;
  RawImage& operator=(const RawImage&) = delete;
  RawImage(RawImage&& other) noexcept { swap(other); }
  RawImage& operator=(RawImage&& other) noexcept {
    swap(other);
    return *this;
  }
  ~RawImage() { std::free(pixels); }

  void swap(RawImage& other) noexcept {
    std::uint8_t* p = pixels;
    pixels = other.pixels;
    other.pixels = p;
    std::int32_t w = width;
    width = other.width;
    other.width = w;
    std::int32_t h = height;
    height = other.height;
    other.height = h;
    PixelFormat f = format;
    format = other.format;
    other.format = f;
    const int o = orientation;
    orientation = other.orientation;
    other.orientation = o;
  }
};

std::int32_t channelsOf(PixelFormat format) noexcept {
  switch (format) {
    case PixelFormat::Gray8:
      return 1;
    case PixelFormat::RGB888:
    case PixelFormat::BGR888:
      return 3;
    case PixelFormat::RGBA8888:
    case PixelFormat::BGRA8888:
      return 4;
    default:
      return 0;
  }
}

// Every pixel allocation goes through here: caps and overflow are checked on
// the unsigned widths, before the product can wrap.
std::size_t checkedPixelBytes(std::int32_t width, std::int32_t height, std::int32_t channels,
                              const DecodeOptions& options) {
  if (width <= 0 || height <= 0) {
    throw Error(Error::Code::DecodeFailed, "decode: empty image");
  }
  if (width > options.maxWidth || height > options.maxHeight) {
    throw Error(Error::Code::UnsupportedFormat,
                "decode: image extent exceeds the configured maxWidth/maxHeight");
  }
  if (channels <= 0) {
    throw Error(Error::Code::UnsupportedFormat, "decode: unsupported target pixel format");
  }
  const std::size_t rows = static_cast<std::size_t>(width);
  if (rows > std::numeric_limits<std::size_t>::max() / static_cast<std::size_t>(height)) {
    throw Error(Error::Code::UnsupportedFormat, "decode: pixel count overflows size_t");
  }
  const std::size_t pixels = rows * static_cast<std::size_t>(height);
  if (pixels > std::numeric_limits<std::size_t>::max() / static_cast<std::size_t>(channels)) {
    throw Error(Error::Code::UnsupportedFormat, "decode: byte size overflows size_t");
  }
  const std::size_t bytes = pixels * static_cast<std::size_t>(channels);
  if (bytes > options.maxDecodedBytes) {
    throw Error(Error::Code::UnsupportedFormat,
                "decode: decoded image exceeds the configured maxDecodedBytes");
  }
  return bytes;
}

std::uint8_t* allocPixels(std::int32_t width, std::int32_t height, PixelFormat format,
                          const DecodeOptions& options) {
  const std::int32_t channels = channelsOf(format);
  if (channels == 0) {
    throw Error(Error::Code::UnsupportedFormat, "decode: unsupported target pixel format");
  }
  const std::size_t bytes = checkedPixelBytes(width, height, channels, options);
  std::uint8_t* pixels = static_cast<std::uint8_t*>(std::malloc(bytes));
  if (pixels == nullptr) {
    throw Error(Error::Code::OutOfMemory, "decode: pixel allocation failed");
  }
  return pixels;
}

// EXIF orientation lookup, shared by JPEG (APP1) and WebP (EXIF chunk). Both
// carry a TIFF block; PNG is ignored by contract. Guarded with its two callers:
// a build without those codecs (iOS) would otherwise carry three unused
// internal functions into the target.
#if defined(NITRO_ONNX_VISION_HAVE_JPEG) || defined(NITRO_ONNX_VISION_HAVE_WEBP)
int readTiffOrientation(const std::uint8_t* tiff, std::size_t size) noexcept {
  if (tiff == nullptr || size < 8) {
    return 1;
  }
  auto read16 = [](const std::uint8_t* p, bool little) -> std::uint16_t {
    return little ? static_cast<std::uint16_t>((p[1] << 8) | p[0])
                  : static_cast<std::uint16_t>((p[0] << 8) | p[1]);
  };
  auto read32 = [](const std::uint8_t* p, bool little) -> std::uint32_t {
    return little ? (static_cast<std::uint32_t>(p[3]) << 24) |
                        (static_cast<std::uint32_t>(p[2]) << 16) |
                        (static_cast<std::uint32_t>(p[1]) << 8) | p[0]
                  : (static_cast<std::uint32_t>(p[0]) << 24) |
                        (static_cast<std::uint32_t>(p[1]) << 16) |
                        (static_cast<std::uint32_t>(p[2]) << 8) | p[3];
  };

  const bool little = tiff[0] == 'I' && tiff[1] == 'I';
  if (!little && !(tiff[0] == 'M' && tiff[1] == 'M')) {
    return 1;
  }
  if (read16(tiff + 2, little) != 42) {
    return 1;
  }

  // Offsets in the block are attacker controlled, so every bound is checked as
  // a subtraction from the remaining size: `ifdOffset + 2 > size` wraps for
  // the top two uint32 values and would let the read below run off the block.
  const std::uint32_t ifdOffset = read32(tiff + 4, little);
  const std::size_t ifd = static_cast<std::size_t>(ifdOffset);
  if (ifd > size || size - ifd < 2) {
    return 1;
  }
  const std::uint16_t count = read16(tiff + ifd, little);
  const std::size_t entries = ifd + 2;
  const std::size_t entryBytes = static_cast<std::size_t>(count) * 12;
  if (entries > size || entryBytes > size - entries) {
    return 1;
  }

  for (std::uint16_t i = 0; i < count; ++i) {
    const std::uint8_t* entry = tiff + entries + static_cast<std::size_t>(i) * 12;
    if (read16(entry, little) == 0x0112) {  // Orientation
      const std::uint16_t value = read16(entry + 8, little);
      if (value >= 1 && value <= 8) {
        return static_cast<int>(value);
      }
      return 1;
    }
  }
  return 1;
}

#endif

#if defined(NITRO_ONNX_VISION_HAVE_JPEG)
int jpegOrientation(const std::uint8_t* bytes, std::size_t size) noexcept {
  std::size_t offset = 2;  // past SOI
  while (offset + 4 <= size) {
    if (bytes[offset] != 0xFF) {
      return 1;
    }
    const std::uint8_t marker = bytes[offset + 1];
    if (marker == 0xD8 || marker == 0x01 || (marker >= 0xD0 && marker <= 0xD7)) {
      offset += 2;
      continue;
    }
    const std::size_t length = (static_cast<std::size_t>(bytes[offset + 2]) << 8) |
                               bytes[offset + 3];
    if (length < 2 || size - offset < 2 + length) {
      return 1;
    }
    if (marker == 0xE1 && length >= 8 && std::memcmp(bytes + offset + 4, "Exif\0\0", 6) == 0) {
      const std::uint8_t* tiff = bytes + offset + 10;
      const std::size_t tiffSize = length - 8;
      return readTiffOrientation(tiff, tiffSize);
    }
    if (marker == 0xDA) {  // start of scan: no EXIF beyond this point
      return 1;
    }
    offset += 2 + length;
  }
  return 1;
}

#endif

#if defined(NITRO_ONNX_VISION_HAVE_WEBP)
int webpOrientation(const std::uint8_t* bytes, std::size_t size) noexcept {
  if (size < 12) {
    return 1;
  }
  std::size_t offset = 12;  // "RIFF" + size + "WEBP"
  while (offset + 8 <= size) {
    const std::size_t chunkSize = (static_cast<std::size_t>(bytes[offset + 4]) << 24) |
                                  (static_cast<std::size_t>(bytes[offset + 5]) << 16) |
                                  (static_cast<std::size_t>(bytes[offset + 6]) << 8) |
                                  bytes[offset + 7];
    const std::uint8_t* payload = bytes + offset + 8;
    if (chunkSize > size - offset - 8) {
      return 1;
    }
    if (std::memcmp(bytes + offset, "EXIF", 4) == 0) {
      // Some writers prefix the TIFF block with "Exif\0\0", some do not.
      if (chunkSize >= 6 && std::memcmp(payload, "Exif\0\0", 6) == 0) {
        return readTiffOrientation(payload + 6, chunkSize - 6);
      }
      return readTiffOrientation(payload, chunkSize);
    }
    offset += 8 + chunkSize + (chunkSize & 1u);  // chunks are even-sized
  }
  return 1;
}

#endif

void swapRedBlue(RawImage& image) {
  const std::int32_t channels = channelsOf(image.format);
  const std::size_t pixels = static_cast<std::size_t>(image.width) * image.height;
  std::uint8_t* p = image.pixels;
  if (channels < 3) {
    return;
  }
  for (std::size_t i = 0; i < pixels; ++i) {
    std::uint8_t temp = p[0];
    p[0] = p[2];
    p[2] = temp;
    p += channels;
  }
  image.format = channels == 3 ? PixelFormat::BGR888 : PixelFormat::BGRA8888;
}

// RGBA -> RGB: the alpha plane is simply dropped, which is what AlphaMode::Drop
// means before normalize ever runs.
void stripAlpha(RawImage& image) {
  const std::size_t pixels = static_cast<std::size_t>(image.width) * image.height;
  std::uint8_t* dst = image.pixels;
  std::uint8_t* src = image.pixels;
  for (std::size_t i = 0; i < pixels; ++i) {
    dst[0] = src[0];
    dst[1] = src[1];
    dst[2] = src[2];
    dst += 3;
    src += 4;
  }
  image.format = PixelFormat::RGB888;
}

void toGray(RawImage& image) {
  const std::int32_t channels = channelsOf(image.format);
  const std::size_t pixels = static_cast<std::size_t>(image.width) * image.height;
  std::uint8_t* src = image.pixels;
  for (std::size_t i = 0; i < pixels; ++i) {
    // BT.601 luma weights, integer maths: 0.299R + 0.587G + 0.114B.
    const std::uint32_t r = src[0];
    const std::uint32_t g = channels > 1 ? src[1] : r;
    const std::uint32_t b = channels > 2 ? src[2] : r;
    src[0] = static_cast<std::uint8_t>((76 * r + 150 * g + 30 * b) >> 8);
    src += channels;
  }
  image.format = PixelFormat::Gray8;
}

void convertChannels(RawImage& image, PixelFormat target) {
  if (image.format == target) {
    return;
  }
  const bool needSwap = (image.format == PixelFormat::RGB888 && target == PixelFormat::BGR888) ||
                        (image.format == PixelFormat::RGBA8888 && target == PixelFormat::BGRA8888);
  const bool needStrip = (image.format == PixelFormat::RGBA8888 &&
                          (target == PixelFormat::RGB888 || target == PixelFormat::BGR888));
  const bool needGray = target == PixelFormat::Gray8 &&
                        (image.format == PixelFormat::RGB888 ||
                         image.format == PixelFormat::RGBA8888 ||
                         image.format == PixelFormat::BGR888 ||
                         image.format == PixelFormat::BGRA8888);
  if (needGray) {
    toGray(image);
    return;
  }
  if (needStrip) {
    stripAlpha(image);
    if (target == PixelFormat::BGR888) {
      swapRedBlue(image);
    }
    return;
  }
  if (needSwap) {
    swapRedBlue(image);
    return;
  }
  throw Error(Error::Code::UnsupportedFormat,
              "decode: cannot convert the decoded layout to the requested pixel format");
}

// EXIF cases 2..8. All of them are lossless re-indexing of a tightly packed
// buffer, so they run before the padded ImageBuffer exists.
void applyOrientation(RawImage& image, const DecodeOptions& options) {
  const int orientation = image.orientation;
  if (orientation <= 1 || orientation > 8) {
    return;
  }
  const std::int32_t channels = channelsOf(image.format);
  const std::size_t pixelBytes = static_cast<std::size_t>(channels);
  const std::int32_t width = image.width;
  const std::int32_t height = image.height;
  const bool transposed = orientation >= 5;

  const std::int32_t outWidth = transposed ? height : width;
  const std::int32_t outHeight = transposed ? width : height;
  std::uint8_t* out = allocPixels(outWidth, outHeight, image.format, options);

  for (std::int32_t y = 0; y < outHeight; ++y) {
    for (std::int32_t x = 0; x < outWidth; ++x) {
      std::int32_t sx = 0;
      std::int32_t sy = 0;
      switch (orientation) {
        case 2:  // mirror horizontal
          sx = width - 1 - x;
          sy = y;
          break;
        case 3:  // rotate 180
          sx = width - 1 - x;
          sy = height - 1 - y;
          break;
        case 4:  // mirror vertical
          sx = x;
          sy = height - 1 - y;
          break;
        case 5:  // transpose
          sx = y;
          sy = x;
          break;
        case 6:  // rotate 90 clockwise
          sx = y;
          sy = height - 1 - x;
          break;
        case 7:  // transverse
          sx = width - 1 - y;
          sy = height - 1 - x;
          break;
        case 8:  // rotate 90 counter-clockwise
          sx = width - 1 - y;
          sy = x;
          break;
        default:
          break;
      }
      std::memcpy(out + (static_cast<std::size_t>(y) * outWidth + x) * pixelBytes,
                  image.pixels + (static_cast<std::size_t>(sy) * width + sx) * pixelBytes,
                  pixelBytes);
    }
  }

  std::free(image.pixels);
  image.pixels = out;
  image.width = outWidth;
  image.height = outHeight;
  image.orientation = 1;
}

// Copies the tight decode result into an owned ImageBuffer with aligned strides.
ImageBuffer wrap(RawImage&& image) {
  ImageBuffer buffer = ImageBuffer::alloc(image.width, image.height, image.format);
  const MutableImageView view = buffer.mutableView();
  const std::int32_t channels = channelsOf(image.format);
  const std::size_t rowBytes = static_cast<std::size_t>(image.width) * channels;
  for (std::int32_t y = 0; y < image.height; ++y) {
    std::memcpy(view.planes[0].data + static_cast<std::size_t>(y) * view.planes[0].rowStride,
                image.pixels + static_cast<std::size_t>(y) * rowBytes, rowBytes);
  }
  return buffer;
}

}  // namespace

#if defined(NITRO_ONNX_VISION_HAVE_JPEG)
namespace {

struct JpegErrorHandler {
  jpeg_error_mgr base;
  std::jmp_buf jump;
  char message[JMSG_LENGTH_MAX];
  void* pending;  // pixels allocated inside the guard, freed on a fatal error
};

extern "C" void jpegErrorExit(j_common_ptr cinfo) {
  auto* handler = reinterpret_cast<JpegErrorHandler*>(cinfo->err);
  (*cinfo->err->format_message)(cinfo, handler->message);
  std::longjmp(handler->jump, 1);
}

extern "C" void jpegEmitMessage(j_common_ptr, int) {}

RawImage decodeJpeg(const std::uint8_t* bytes, std::size_t size, PixelFormat target,
                    std::uint8_t scaleDenom, const DecodeOptions& options) {
  RawImage image;
  image.orientation = jpegOrientation(bytes, size);

  const bool wantGray = target == PixelFormat::Gray8;
  const bool wantAlpha = target == PixelFormat::RGBA8888 || target == PixelFormat::BGRA8888;
  const PixelFormat native = wantGray ? PixelFormat::Gray8
                                      : (wantAlpha ? PixelFormat::RGBA8888 : PixelFormat::RGB888);

  jpeg_decompress_struct cinfo;
  JpegErrorHandler handler;
  std::memset(&handler, 0, sizeof(handler));
  cinfo.err = jpeg_std_error(&handler.base);
  handler.base.error_exit = jpegErrorExit;
  handler.base.emit_message = jpegEmitMessage;

  if (setjmp(handler.jump)) {
    jpeg_destroy_decompress(&cinfo);
    std::free(handler.pending);
    throw Error(Error::Code::DecodeFailed, std::string("JPEG: ") + handler.message);
  }

  jpeg_create_decompress(&cinfo);
  jpeg_mem_src(&cinfo, const_cast<unsigned char*>(bytes),
               static_cast<unsigned long>(size));
  if (jpeg_read_header(&cinfo, TRUE) != JPEG_HEADER_OK) {
    jpeg_destroy_decompress(&cinfo);
    throw Error(Error::Code::DecodeFailed, "JPEG: no frame header");
  }

  cinfo.out_color_space = wantGray ? JCS_GRAYSCALE
                                   : (wantAlpha ? JCS_EXT_RGBA : JCS_EXT_RGB);
  cinfo.scale_num = 1;
  cinfo.scale_denom = scaleDenom;
  jpeg_start_decompress(&cinfo);

  const std::int32_t width = static_cast<std::int32_t>(cinfo.output_width);
  const std::int32_t height = static_cast<std::int32_t>(cinfo.output_height);
  const std::int32_t channels = cinfo.output_components;
  if (width <= 0 || height <= 0 || channels != channelsOf(native)) {
    jpeg_destroy_decompress(&cinfo);
    throw Error(Error::Code::DecodeFailed, "JPEG: unexpected output layout");
  }

  const std::size_t rowBytes = static_cast<std::size_t>(width) * channels;
  handler.pending = std::malloc(checkedPixelBytes(width, height, channels, options));
  if (handler.pending == nullptr) {
    jpeg_destroy_decompress(&cinfo);
    throw Error(Error::Code::OutOfMemory, "JPEG: pixel allocation failed");
  }
  auto* pixels = static_cast<std::uint8_t*>(handler.pending);

  while (cinfo.output_scanline < cinfo.output_height) {
    JSAMPROW row = pixels + rowBytes * static_cast<std::size_t>(cinfo.output_scanline);
    jpeg_read_scanlines(&cinfo, &row, 1);
  }
  jpeg_finish_decompress(&cinfo);
  jpeg_destroy_decompress(&cinfo);

  handler.pending = nullptr;
  image.pixels = pixels;
  image.width = width;
  image.height = height;
  image.format = native;
  return image;
}

}  // namespace
#endif  // JPEG

#if defined(NITRO_ONNX_VISION_HAVE_PNG)
namespace {

struct PngState {
  const std::uint8_t* bytes;
  std::size_t size;
  std::size_t offset;
  void* pending;
  void* pendingRows;
  const char* message;
};

extern "C" void pngError(png_structp png, png_const_charp message) {
  auto* state = static_cast<PngState*>(png_get_error_ptr(png));
  if (state != nullptr) {
    state->message = message != nullptr ? message : "unknown error";
  }
  png_longjmp(png, 1);
}

extern "C" void pngWarning(png_structp, png_const_charp) {}

extern "C" void pngRead(png_structp png, png_bytep data, png_size_t length) {
  auto* state = static_cast<PngState*>(png_get_io_ptr(png));
  // Subtraction, not `offset + length > size`: the addition wraps on a 32-bit
  // size_t and lets a huge request through to memcpy.
  if (state->offset > state->size || length > state->size - state->offset) {
    pngError(png, "truncated PNG stream");
  }
  std::memcpy(data, state->bytes + state->offset, length);
  state->offset += length;
}

RawImage decodePng(const std::uint8_t* bytes, std::size_t size, PixelFormat target,
                   const DecodeOptions& options) {
  RawImage image;
  PngState state{bytes, size, 0, nullptr, nullptr, ""};

  png_structp png = png_create_read_struct(PNG_LIBPNG_VER_STRING, &state, pngError, pngWarning);
  if (png == nullptr) {
    throw Error(Error::Code::OutOfMemory, "PNG: read struct allocation failed");
  }
  png_infop info = png_create_info_struct(png);
  if (info == nullptr) {
    png_destroy_read_struct(&png, nullptr, nullptr);
    throw Error(Error::Code::OutOfMemory, "PNG: info struct allocation failed");
  }

  if (setjmp(png_jmpbuf(png))) {
    png_destroy_read_struct(&png, &info, nullptr);
    std::free(state.pending);
    std::free(state.pendingRows);
    throw Error(Error::Code::DecodeFailed, std::string("PNG: ") + state.message);
  }

  png_set_read_fn(png, &state, pngRead);
  png_read_info(png, info);

  png_uint_32 width = 0;
  png_uint_32 height = 0;
  int bitDepth = 0;
  int colorType = 0;
  png_get_IHDR(png, info, &width, &height, &bitDepth, &colorType, nullptr, nullptr, nullptr);

  if (bitDepth == 16) {
    png_destroy_read_struct(&png, &info, nullptr);
    throw Error(Error::Code::UnsupportedFormat, "PNG: 16-bit images are out of P1 scope");
  }
  if (width == 0 || height == 0) {
    png_destroy_read_struct(&png, &info, nullptr);
    throw Error(Error::Code::DecodeFailed, "PNG: empty image");
  }
  // Check the unsigned IHDR extents against the caps before narrowing to int32.
  if (width > static_cast<png_uint_32>(options.maxWidth) ||
      height > static_cast<png_uint_32>(options.maxHeight) ||
      width > static_cast<png_uint_32>(std::numeric_limits<std::int32_t>::max()) ||
      height > static_cast<png_uint_32>(std::numeric_limits<std::int32_t>::max())) {
    png_destroy_read_struct(&png, &info, nullptr);
    throw Error(Error::Code::UnsupportedFormat,
                "PNG: image extent exceeds the configured maxWidth/maxHeight");
  }

  if (colorType == PNG_COLOR_TYPE_PALETTE) {
    png_set_palette_to_rgb(png);
  }
  if (colorType == PNG_COLOR_TYPE_GRAY && bitDepth < 8) {
    png_set_expand_gray_1_2_4_to_8(png);
  }
  if (png_get_valid(png, info, PNG_INFO_tRNS) != 0) {
    png_set_tRNS_to_alpha(png);
  }
  png_set_interlace_handling(png);

  // All transforms must be declared before the single png_read_update_info();
  // calling it twice makes libpng abort. So the decisions below are taken from
  // the IHDR and tRNS state, not from the post-transform channel count.
  const bool wantGray = target == PixelFormat::Gray8;
  const bool wantAlpha = target == PixelFormat::RGBA8888 || target == PixelFormat::BGRA8888;
  const bool sourceGray =
      colorType == PNG_COLOR_TYPE_GRAY || colorType == PNG_COLOR_TYPE_GRAY_ALPHA;
  const bool sourceAlpha = colorType == PNG_COLOR_TYPE_RGB_ALPHA ||
                           colorType == PNG_COLOR_TYPE_GRAY_ALPHA ||
                           colorType == PNG_COLOR_TYPE_PALETTE ||
                           png_get_valid(png, info, PNG_INFO_tRNS) != 0;

  if (wantGray && !sourceGray) {
    png_set_rgb_to_gray_fixed(png, 1, -1, -1);
  } else if (!wantGray && sourceGray) {
    png_set_gray_to_rgb(png);
  }
  if (wantAlpha && !sourceAlpha) {
    png_set_filler(png, 0xFF, PNG_FILLER_AFTER);
  } else if (!wantAlpha && sourceAlpha) {
    png_set_strip_alpha(png);
  }
  png_read_update_info(png, info);

  const std::int32_t channels = static_cast<std::int32_t>(png_get_channels(png, info));
  const PixelFormat native = channels == 1 ? PixelFormat::Gray8
                                           : (channels == 3 ? PixelFormat::RGB888
                                                            : PixelFormat::RGBA8888);
  const std::size_t rowBytes = png_get_rowbytes(png, info);

  if (rowBytes > std::numeric_limits<std::size_t>::max() / static_cast<std::size_t>(height)) {
    png_destroy_read_struct(&png, &info, nullptr);
    throw Error(Error::Code::UnsupportedFormat, "PNG: row bytes overflow size_t");
  }
  const std::size_t pixelBytes = rowBytes * static_cast<std::size_t>(height);
  if (pixelBytes > options.maxDecodedBytes) {
    png_destroy_read_struct(&png, &info, nullptr);
    throw Error(Error::Code::UnsupportedFormat,
                "PNG: decoded image exceeds the configured maxDecodedBytes");
  }
  state.pending = std::malloc(pixelBytes);
  if (state.pending == nullptr) {
    png_destroy_read_struct(&png, &info, nullptr);
    throw Error(Error::Code::OutOfMemory, "PNG: pixel allocation failed");
  }
  auto* pixels = static_cast<std::uint8_t*>(state.pending);
  auto* rows = static_cast<png_bytep*>(std::malloc(sizeof(png_bytep) * height));
  if (rows == nullptr) {
    std::free(state.pending);
    png_destroy_read_struct(&png, &info, nullptr);
    throw Error(Error::Code::OutOfMemory, "PNG: row table allocation failed");
  }
  state.pendingRows = rows;
  for (png_uint_32 y = 0; y < height; ++y) {
    rows[y] = pixels + rowBytes * y;
  }
  png_read_image(png, rows);
  png_read_end(png, nullptr);
  std::free(rows);
  png_destroy_read_struct(&png, &info, nullptr);

  state.pending = nullptr;
  image.pixels = pixels;
  image.width = static_cast<std::int32_t>(width);
  image.height = static_cast<std::int32_t>(height);
  image.format = native;
  return image;
}

}  // namespace
#endif  // PNG

#if defined(NITRO_ONNX_VISION_HAVE_WEBP)
namespace {

RawImage decodeWebp(const std::uint8_t* bytes, std::size_t size, PixelFormat /*target*/,
                    const DecodeOptions& options) {
  RawImage image;
  image.orientation = webpOrientation(bytes, size);

  int width = 0;
  int height = 0;
  if (WebPGetInfo(bytes, size, &width, &height) == 0 || width <= 0 || height <= 0) {
    throw Error(Error::Code::DecodeFailed, "WebP: no usable frame header");
  }

  // Always decode RGBA: it is the only WebP entry point that accepts a
  // destination stride, and convertChannels() reduces it to the target.
  std::uint8_t* pixels = allocPixels(width, height, PixelFormat::RGBA8888, options);
  const std::size_t bufferBytes =
      static_cast<std::size_t>(width) * height * channelsOf(PixelFormat::RGBA8888);
  std::uint8_t* decoded = WebPDecodeRGBAInto(bytes, size, pixels, bufferBytes, width * 4);
  if (decoded == nullptr) {
    std::free(pixels);
    throw Error(Error::Code::DecodeFailed, "WebP: bitstream rejected");
  }

  image.pixels = pixels;
  image.width = width;
  image.height = height;
  image.format = PixelFormat::RGBA8888;
  return image;
}

}  // namespace
#endif  // WEBP

ImageContainer identify(const std::uint8_t* bytes, std::size_t size) noexcept {
  if (bytes == nullptr) {
    return ImageContainer::Unknown;
  }
  if (size >= 3 && bytes[0] == 0xFF && bytes[1] == 0xD8 && bytes[2] == 0xFF) {
    return ImageContainer::Jpeg;
  }
  if (size >= 8 && bytes[0] == 0x89 && bytes[1] == 'P' && bytes[2] == 'N' && bytes[3] == 'G' &&
      bytes[4] == 0x0D && bytes[5] == 0x0A && bytes[6] == 0x1A && bytes[7] == 0x0A) {
    return ImageContainer::Png;
  }
  if (size >= 12 && std::memcmp(bytes, "RIFF", 4) == 0 &&
      std::memcmp(bytes + 8, "WEBP", 4) == 0) {
    return ImageContainer::Webp;
  }
  // ISO-BMFF: "ftyp" at offset 4, then the major brand at offset 8.
  if (size >= 12 && std::memcmp(bytes + 4, "ftyp", 4) == 0) {
    const std::uint8_t* brand = bytes + 8;
    const bool heic = std::memcmp(brand, "heic", 4) == 0 || std::memcmp(brand, "heix", 4) == 0 ||
                      std::memcmp(brand, "heim", 4) == 0 || std::memcmp(brand, "heis", 4) == 0 ||
                      std::memcmp(brand, "hevc", 4) == 0 || std::memcmp(brand, "hevx", 4) == 0;
    const bool heifGeneric = std::memcmp(brand, "mif1", 4) == 0 || std::memcmp(brand, "msf1", 4) == 0;
    if (heic || heifGeneric) {
      return ImageContainer::Heic;
    }
  }
  return ImageContainer::Unknown;
}

ImageBuffer decode(const std::uint8_t* bytes, std::size_t size, const DecodeOptions& options) {
  if (bytes == nullptr || size == 0) {
    throw Error(Error::Code::InvalidArgument, "decode: empty input");
  }
  if (options.scaleDenomHint != 1 && options.scaleDenomHint != 2 &&
      options.scaleDenomHint != 4 && options.scaleDenomHint != 8) {
    throw Error(Error::Code::InvalidArgument,
                "decode: scaleDenomHint must be 1, 2, 4 or 8");
  }
  if (options.maxWidth <= 0 || options.maxHeight <= 0 || options.maxDecodedBytes == 0) {
    throw Error(Error::Code::InvalidArgument,
                "decode: maxWidth, maxHeight and maxDecodedBytes must be positive");
  }
  if (channelsOf(options.targetFormat) == 0) {
    throw Error(Error::Code::UnsupportedFormat,
                "decode: targetFormat must be a single-plane 8-bit format");
  }

  const ImageContainer container = identify(bytes, size);
  RawImage image;
  switch (container) {
    case ImageContainer::Jpeg:
#if defined(NITRO_ONNX_VISION_HAVE_JPEG)
      image = decodeJpeg(bytes, size, options.targetFormat, options.scaleDenomHint, options);
#else
      throw Error(Error::Code::UnsupportedFormat,
                  "decode: this build has no JPEG decoder");
#endif
      break;
    case ImageContainer::Png:
#if defined(NITRO_ONNX_VISION_HAVE_PNG)
      if (options.scaleDenomHint != 1) {
        throw Error(Error::Code::InvalidArgument, "decode: scaleDenomHint only applies to JPEG");
      }
      image = decodePng(bytes, size, options.targetFormat, options);
#else
      throw Error(Error::Code::UnsupportedFormat,
                  "decode: this build has no PNG decoder");
#endif
      break;
    case ImageContainer::Webp:
#if defined(NITRO_ONNX_VISION_HAVE_WEBP)
      if (options.scaleDenomHint != 1) {
        throw Error(Error::Code::InvalidArgument, "decode: scaleDenomHint only applies to JPEG");
      }
      image = decodeWebp(bytes, size, options.targetFormat, options);
#else
      throw Error(Error::Code::UnsupportedFormat,
                  "decode: this build has no WebP decoder");
#endif
      break;
    case ImageContainer::Heic:
      throw Error(Error::Code::UnsupportedOperation,
                  "decode: HEIC is decoded by the platform layer (iOS ImageIO, Android "
                  "ImageDecoder); hand the result to decodePlatform()");
    case ImageContainer::Unknown:
      throw Error(Error::Code::UnsupportedFormat, "decode: unrecognised container");
  }

  convertChannels(image, options.targetFormat);
  if (options.orientation == Orientation::Apply) {
    applyOrientation(image, options);
  }
  return wrap(std::move(image));
}

}  // namespace nitro_onnx::vision
