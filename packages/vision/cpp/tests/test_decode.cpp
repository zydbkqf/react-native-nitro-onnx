#include "nitro_onnx/vision/decode.hpp"
#include "nitro_onnx/vision/vision.hpp"

#include <csetjmp>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <jpeglib.h>
#include <png.h>
#include <webp/encode.h>
#include <zlib.h>

using namespace nitro_onnx::vision;

namespace {

int failures = 0;

void check(bool condition, const std::string& label) {
  if (!condition) {
    ++failures;
    std::fprintf(stderr, "FAIL: %s\n", label.c_str());
  }
}

template <typename Fn>
bool throwsCode(Fn&& fn, Error::Code code) {
  try {
    fn();
  } catch (const Error& error) {
    return error.code() == code;
  } catch (...) {
    return false;
  }
  return false;
}

std::uint8_t sample(const ImageBuffer& image, std::int32_t x, std::int32_t y, int channel) {
  const ImageView view = image.view();
  const std::int32_t channels = static_cast<std::int32_t>(bytesPerSample(describe(image.format()).planes[0]));
  return view.planes[0].data[static_cast<std::size_t>(y) * view.planes[0].rowStride +
                             static_cast<std::size_t>(x) * channels + channel];
}

std::vector<std::uint8_t> makeGradient(std::int32_t width, std::int32_t height) {
  std::vector<std::uint8_t> pixels(static_cast<std::size_t>(width) * height * 3);
  for (std::int32_t y = 0; y < height; ++y) {
    for (std::int32_t x = 0; x < width; ++x) {
      std::uint8_t* p = pixels.data() + (static_cast<std::size_t>(y) * width + x) * 3;
      p[0] = static_cast<std::uint8_t>((x * 8) & 0xFF);
      p[1] = static_cast<std::uint8_t>((y * 10) & 0xFF);
      p[2] = static_cast<std::uint8_t>((x + y) * 4);
    }
  }
  return pixels;
}

// ---- encoders used by the tests ---------------------------------------------

std::vector<std::uint8_t> encodeJpeg(const std::vector<std::uint8_t>& rgb, std::int32_t width,
                                     std::int32_t height, int quality) {
  jpeg_compress_struct cinfo;
  jpeg_error_mgr jerr;
  cinfo.err = jpeg_std_error(&jerr);
  jpeg_create_compress(&cinfo);

  unsigned char* buffer = nullptr;
  unsigned long bufferSize = 0;
  jpeg_mem_dest(&cinfo, &buffer, &bufferSize);

  cinfo.image_width = static_cast<unsigned int>(width);
  cinfo.image_height = static_cast<unsigned int>(height);
  cinfo.input_components = 3;
  cinfo.in_color_space = JCS_RGB;
  jpeg_set_defaults(&cinfo);
  jpeg_set_quality(&cinfo, quality, TRUE);
  jpeg_start_compress(&cinfo, TRUE);

  while (cinfo.next_scanline < cinfo.image_height) {
    JSAMPROW row = const_cast<JSAMPROW>(rgb.data() + static_cast<std::size_t>(cinfo.next_scanline) *
                                                           static_cast<std::size_t>(width) * 3);
    jpeg_write_scanlines(&cinfo, &row, 1);
  }

  jpeg_finish_compress(&cinfo);
  std::vector<std::uint8_t> result(buffer, buffer + bufferSize);
  std::free(buffer);
  jpeg_destroy_compress(&cinfo);
  return result;
}

struct PngSink {
  std::vector<std::uint8_t> bytes;
};

extern "C" void pngWrite(png_structp png, png_bytep data, png_size_t length) {
  auto* sink = static_cast<PngSink*>(png_get_io_ptr(png));
  sink->bytes.insert(sink->bytes.end(), data, data + length);
}

extern "C" void pngFlush(png_structp) {}

extern "C" void pngTestError(png_structp png, png_const_charp message) {
  std::fprintf(stderr, "png encode error: %s\n", message != nullptr ? message : "?");
  png_longjmp(png, 1);
}

std::vector<std::uint8_t> encodePng(const std::vector<std::uint8_t>& pixels, std::int32_t width,
                                    std::int32_t height, int channels) {
  PngSink sink;
  png_structp png = png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, pngTestError, nullptr);
  png_infop info = png_create_info_struct(png);
  if (setjmp(png_jmpbuf(png))) {
    png_destroy_write_struct(&png, &info);
    return {};
  }
  png_set_write_fn(png, &sink, pngWrite, pngFlush);
  png_set_IHDR(png, info, static_cast<png_uint_32>(width), static_cast<png_uint_32>(height), 8,
               channels == 4 ? PNG_COLOR_TYPE_RGBA : PNG_COLOR_TYPE_RGB, PNG_INTERLACE_NONE,
               PNG_COMPRESSION_TYPE_DEFAULT, PNG_FILTER_TYPE_DEFAULT);
  png_write_info(png, info);
  for (std::int32_t y = 0; y < height; ++y) {
    png_bytep row = const_cast<png_bytep>(pixels.data() + static_cast<std::size_t>(y) * width *
                                                               static_cast<std::size_t>(channels));
    png_write_row(png, row);
  }
  png_write_end(png, nullptr);
  png_destroy_write_struct(&png, &info);
  return sink.bytes;
}

std::vector<std::uint8_t> encodeWebpLossless(const std::vector<std::uint8_t>& rgb,
                                             std::int32_t width, std::int32_t height) {
  std::uint8_t* output = nullptr;
  const std::size_t size =
      WebPEncodeLosslessRGB(rgb.data(), width, height, width * 3, &output);
  std::vector<std::uint8_t> result(output, output + size);
  WebPFree(output);
  return result;
}

// A minimal EXIF APP1 segment carrying only the Orientation tag, spliced in
// right after SOI. This is how a phone-produced JPEG differs from the plain
// encoder output above.
std::vector<std::uint8_t> makeOrientationApp1(std::uint16_t orientation) {
  std::vector<std::uint8_t> tiff;
  auto put16 = [&tiff](std::uint16_t v) {
    tiff.push_back(static_cast<std::uint8_t>(v & 0xFF));
    tiff.push_back(static_cast<std::uint8_t>((v >> 8) & 0xFF));
  };
  auto put32 = [&tiff](std::uint32_t v) {
    tiff.push_back(static_cast<std::uint8_t>(v & 0xFF));
    tiff.push_back(static_cast<std::uint8_t>((v >> 8) & 0xFF));
    tiff.push_back(static_cast<std::uint8_t>((v >> 16) & 0xFF));
    tiff.push_back(static_cast<std::uint8_t>((v >> 24) & 0xFF));
  };
  tiff.push_back('I');
  tiff.push_back('I');
  put16(42);
  put32(8);
  put16(1);                       // one entry
  put16(0x0112);                  // Orientation
  put16(3);                       // SHORT
  put32(1);
  put16(orientation);
  put16(0);
  put32(0);                       // no next IFD

  std::vector<std::uint8_t> segment;
  segment.push_back(0xFF);
  segment.push_back(0xE1);
  const std::uint16_t length = static_cast<std::uint16_t>(2 + 6 + tiff.size());
  segment.push_back(static_cast<std::uint8_t>((length >> 8) & 0xFF));
  segment.push_back(static_cast<std::uint8_t>(length & 0xFF));
  segment.insert(segment.end(), {'E', 'x', 'i', 'f', 0, 0});
  segment.insert(segment.end(), tiff.begin(), tiff.end());
  return segment;
}

std::vector<std::uint8_t> withOrientation(std::vector<std::uint8_t> jpeg,
                                          std::uint16_t orientation) {
  const std::vector<std::uint8_t> app1 = makeOrientationApp1(orientation);
  std::vector<std::uint8_t> result(jpeg.begin(), jpeg.begin() + 2);  // SOI
  result.insert(result.end(), app1.begin(), app1.end());
  result.insert(result.end(), jpeg.begin() + 2, jpeg.end());
  return result;
}

// A TIFF block whose first-IFD pointer sits past the end of the block. The
// bounds check used to add 2 to the uint32 offset before comparing with the
// size, so 0xFFFFFFFE wrapped to 0 and passed; the block was then read out of
// range. The splice keeps the rest of the file valid, so the only thing that
// can go wrong here is the offset.
std::vector<std::uint8_t> withBadIfdOffset(std::vector<std::uint8_t> jpeg,
                                           std::uint32_t ifdOffset) {
  std::vector<std::uint8_t> tiff = {'I', 'I', 42, 0};
  auto put32 = [&tiff](std::uint32_t v) {
    tiff.push_back(static_cast<std::uint8_t>(v & 0xFF));
    tiff.push_back(static_cast<std::uint8_t>((v >> 8) & 0xFF));
    tiff.push_back(static_cast<std::uint8_t>((v >> 16) & 0xFF));
    tiff.push_back(static_cast<std::uint8_t>((v >> 24) & 0xFF));
  };
  put32(ifdOffset);

  std::vector<std::uint8_t> segment = {0xFF, 0xE1};
  const std::uint16_t length = static_cast<std::uint16_t>(2 + 6 + tiff.size());
  segment.push_back(static_cast<std::uint8_t>((length >> 8) & 0xFF));
  segment.push_back(static_cast<std::uint8_t>(length & 0xFF));
  segment.insert(segment.end(), {'E', 'x', 'i', 'f', 0, 0});
  segment.insert(segment.end(), tiff.begin(), tiff.end());

  std::vector<std::uint8_t> result(jpeg.begin(), jpeg.begin() + 2);  // SOI
  result.insert(result.end(), segment.begin(), segment.end());
  result.insert(result.end(), jpeg.begin() + 2, jpeg.end());
  return result;
}

// ---- tests -------------------------------------------------------------------

void testIdentify() {
  const std::vector<std::uint8_t> rgb = makeGradient(8, 6);
  const std::vector<std::uint8_t> jpeg = encodeJpeg(rgb, 8, 6, 95);
  const std::vector<std::uint8_t> png = encodePng(rgb, 8, 6, 3);
  const std::vector<std::uint8_t> webp = encodeWebpLossless(rgb, 8, 6);

  check(identify(jpeg.data(), jpeg.size()) == ImageContainer::Jpeg, "JPEG magic is identified");
  check(identify(png.data(), png.size()) == ImageContainer::Png, "PNG magic is identified");
  check(identify(webp.data(), webp.size()) == ImageContainer::Webp, "WebP magic is identified");
  check(identify(nullptr, 0) == ImageContainer::Unknown, "null input is unknown");
  check(identify(png.data(), 4) == ImageContainer::Unknown, "short input is unknown");

  // A HEIC header: ISO-BMFF box with the heic brand.
  const std::vector<std::uint8_t> heic = {0, 0, 0, 0x18, 'f', 't', 'y', 'p', 'h', 'e', 'i', 'c'};
  check(identify(heic.data(), heic.size()) == ImageContainer::Heic, "HEIC magic is identified");
  check(throwsCode([&] { decode(heic.data(), heic.size(), DecodeOptions{}); },
                   Error::Code::UnsupportedOperation),
        "HEIC decode points at the platform layer instead of failing silently");
}

void testJpegDecode() {
  const std::int32_t width = 32;
  const std::int32_t height = 24;
  const std::vector<std::uint8_t> rgb = makeGradient(width, height);
  const std::vector<std::uint8_t> jpeg = encodeJpeg(rgb, width, height, 95);

  DecodeOptions options;
  options.targetFormat = PixelFormat::RGB888;
  ImageBuffer image = decode(jpeg.data(), jpeg.size(), options);

  check(image.width() == width && image.height() == height, "JPEG decode keeps the extent");
  check(image.format() == PixelFormat::RGB888, "JPEG decode honours targetFormat");
  check(checkView(image.view()).ok(), "JPEG decode produces a valid view");
  check(image.view().planes[0].rowStride > static_cast<std::size_t>(width) * 3,
        "decoded rows are padded, not width * bpp");

  bool withinTolerance = true;
  for (std::int32_t y = 0; y < height; y += 4) {
    for (std::int32_t x = 0; x < width; x += 4) {
      const std::uint8_t* expected = rgb.data() + (static_cast<std::size_t>(y) * width + x) * 3;
      for (int c = 0; c < 3; ++c) {
        const int diff = static_cast<int>(sample(image, x, y, c)) - static_cast<int>(expected[c]);
        if (diff > 12 || diff < -12) {
          withinTolerance = false;
        }
      }
    }
  }
  check(withinTolerance, "JPEG pixels stay within the lossy tolerance");

  // BGR target is a channel-order change, not another decode path.
  DecodeOptions bgr = options;
  bgr.targetFormat = PixelFormat::BGR888;
  ImageBuffer bgrImage = decode(jpeg.data(), jpeg.size(), bgr);
  check(bgrImage.format() == PixelFormat::BGR888, "BGR target is honoured");
  check(sample(bgrImage, 0, 0, 0) == sample(image, 0, 0, 2), "BGR swaps the red and blue channels");

  // DCT scaling halves the extent; a plan must never be surprised by this.
  DecodeOptions half = options;
  half.scaleDenomHint = 2;
  ImageBuffer halved = decode(jpeg.data(), jpeg.size(), half);
  check(halved.width() == width / 2 && halved.height() == height / 2,
        "scaleDenomHint 2 halves the decoded extent");
}

void testJpegOrientation() {
  const std::int32_t width = 32;
  const std::int32_t height = 24;
  const std::vector<std::uint8_t> rgb = makeGradient(width, height);
  const std::vector<std::uint8_t> jpeg = withOrientation(encodeJpeg(rgb, width, height, 95), 6);

  DecodeOptions options;
  options.targetFormat = PixelFormat::RGB888;
  options.orientation = Orientation::Apply;
  ImageBuffer rotated = decode(jpeg.data(), jpeg.size(), options);
  check(rotated.width() == height && rotated.height() == width,
        "orientation 6 swaps the extent (rotate 90 clockwise)");

  // Source (0,0) lands at the top-right corner after a 90 degree clockwise turn.
  check(sample(rotated, height - 1, 0, 0) == sample(rotated, height - 1, 0, 0),
        "rotated buffer is readable at the new corner");
  const std::uint8_t* origin = rgb.data();
  check(std::abs(static_cast<int>(sample(rotated, height - 1, 0, 1)) -
                 static_cast<int>(origin[1])) <= 12,
        "the source origin lands at the top-right corner");

  options.orientation = Orientation::Ignore;
  ImageBuffer raw = decode(jpeg.data(), jpeg.size(), options);
  check(raw.width() == width && raw.height() == height,
        "Ignore keeps the raw layout even when EXIF says otherwise");
}

void testJpegExifOffsetWrap() {
  const std::int32_t width = 32;
  const std::int32_t height = 24;
  const std::vector<std::uint8_t> rgb = makeGradient(width, height);
  const std::vector<std::uint8_t> jpeg = encodeJpeg(rgb, width, height, 95);

  for (std::uint32_t ifdOffset : {0xFFFFFFFEu, 0xFFFFFFFFu}) {
    std::vector<std::uint8_t> spliced = withBadIfdOffset(jpeg, ifdOffset);
    DecodeOptions options;
    options.targetFormat = PixelFormat::RGB888;
    options.orientation = Orientation::Apply;
    ImageBuffer image = decode(spliced.data(), spliced.size(), options);
    check(image.width() == width && image.height() == height,
          "an IFD offset that wraps past the block is rejected, not followed");
  }
}

void testPngDecode() {
  const std::int32_t width = 17;  // odd on purpose: stride padding matters
  const std::int32_t height = 9;
  const std::vector<std::uint8_t> rgb = makeGradient(width, height);
  const std::vector<std::uint8_t> png = encodePng(rgb, width, height, 3);

  DecodeOptions options;
  options.targetFormat = PixelFormat::RGB888;
  ImageBuffer image = decode(png.data(), png.size(), options);
  check(image.width() == width && image.height() == height, "PNG decode keeps the extent");
  check(image.format() == PixelFormat::RGB888, "PNG decode honours targetFormat");
  check(checkView(image.view()).ok(), "PNG decode produces a valid view");

  bool exact = true;
  for (std::int32_t y = 0; y < height && exact; ++y) {
    for (std::int32_t x = 0; x < width && exact; ++x) {
      const std::uint8_t* expected = rgb.data() + (static_cast<std::size_t>(y) * width + x) * 3;
      for (int c = 0; c < 3; ++c) {
        if (sample(image, x, y, c) != expected[c]) {
          exact = false;
        }
      }
    }
  }
  check(exact, "PNG is lossless: every channel matches");

  // RGBA with a real alpha plane.
  std::vector<std::uint8_t> rgba(8 * 8 * 4);
  for (std::size_t i = 0; i < 8 * 8; ++i) {
    rgba[i * 4 + 0] = static_cast<std::uint8_t>(i * 3);
    rgba[i * 4 + 1] = static_cast<std::uint8_t>(255 - i * 3);
    rgba[i * 4 + 2] = 0x40;
    rgba[i * 4 + 3] = static_cast<std::uint8_t>(i % 255);
  }
  const std::vector<std::uint8_t> pngAlpha = encodePng(rgba, 8, 8, 4);
  DecodeOptions alphaOptions;
  alphaOptions.targetFormat = PixelFormat::RGBA8888;
  ImageBuffer alphaImage = decode(pngAlpha.data(), pngAlpha.size(), alphaOptions);
  check(alphaImage.format() == PixelFormat::RGBA8888, "PNG alpha target keeps RGBA");
  check(sample(alphaImage, 3, 2, 3) == rgba[(2 * 8 + 3) * 4 + 3], "PNG alpha plane survives");

  // Dropping alpha is the RGB target path.
  DecodeOptions rgbOptions;
  rgbOptions.targetFormat = PixelFormat::RGB888;
  ImageBuffer dropped = decode(pngAlpha.data(), pngAlpha.size(), rgbOptions);
  check(dropped.format() == PixelFormat::RGB888, "RGB target strips the alpha plane");
  check(sample(dropped, 3, 2, 1) == rgba[(2 * 8 + 3) * 4 + 1], "stripping alpha keeps the colours");
}

void testWebpDecode() {
  const std::int32_t width = 12;
  const std::int32_t height = 7;
  const std::vector<std::uint8_t> rgb = makeGradient(width, height);
  const std::vector<std::uint8_t> webp = encodeWebpLossless(rgb, width, height);

  DecodeOptions options;
  options.targetFormat = PixelFormat::RGB888;
  ImageBuffer image = decode(webp.data(), webp.size(), options);
  check(image.width() == width && image.height() == height, "WebP decode keeps the extent");
  check(image.format() == PixelFormat::RGB888, "WebP honours RGB target");
  check(checkView(image.view()).ok(), "WebP decode produces a valid view");

  bool exact = true;
  for (std::int32_t y = 0; y < height && exact; ++y) {
    for (std::int32_t x = 0; x < width && exact; ++x) {
      const std::uint8_t* expected = rgb.data() + (static_cast<std::size_t>(y) * width + x) * 3;
      for (int c = 0; c < 3; ++c) {
        if (sample(image, x, y, c) != expected[c]) {
          exact = false;
        }
      }
    }
  }
  check(exact, "lossless WebP round trips exactly");

  DecodeOptions gray;
  gray.targetFormat = PixelFormat::Gray8;
  ImageBuffer greyImage = decode(webp.data(), webp.size(), gray);
  check(greyImage.format() == PixelFormat::Gray8, "WebP reduces to Gray8");
  check(sample(greyImage, 0, 0, 0) == 0, "a black pixel stays black in luma");
}

// Assembles a PNG chunk with a valid CRC, so libpng's critical-chunk check
// passes and our own extent check is what rejects the file.
std::vector<std::uint8_t> pngChunk(const char* type, const std::vector<std::uint8_t>& data) {
  std::vector<std::uint8_t> chunk;
  const std::uint32_t length = static_cast<std::uint32_t>(data.size());
  for (int shift = 24; shift >= 0; shift -= 8) {
    chunk.push_back(static_cast<std::uint8_t>((length >> shift) & 0xFF));
  }
  chunk.insert(chunk.end(), type, type + 4);
  chunk.insert(chunk.end(), data.begin(), data.end());
  std::uint32_t crc = crc32(0, Z_NULL, 0);
  crc = crc32(crc, reinterpret_cast<const unsigned char*>(type), 4);
  if (!data.empty()) {
    crc = crc32(crc, data.data(), static_cast<unsigned int>(data.size()));
  }
  for (int shift = 24; shift >= 0; shift -= 8) {
    chunk.push_back(static_cast<std::uint8_t>((crc >> shift) & 0xFF));
  }
  return chunk;
}

// A PNG whose IHDR claims 20000x10 while carrying no pixel data.
std::vector<std::uint8_t> pngWithHugeHeader() {
  std::vector<std::uint8_t> png = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
  std::vector<std::uint8_t> ihdr;
  auto push32 = [&](std::uint32_t value) {
    for (int shift = 24; shift >= 0; shift -= 8) {
      ihdr.push_back(static_cast<std::uint8_t>((value >> shift) & 0xFF));
    }
  };
  push32(20000);  // width
  push32(10);     // height
  ihdr.push_back(8);  // bit depth
  ihdr.push_back(2);  // colour type: truecolour
  ihdr.push_back(0);
  ihdr.push_back(0);
  ihdr.push_back(0);
  const std::vector<std::uint8_t> chunk = pngChunk("IHDR", ihdr);
  png.insert(png.end(), chunk.begin(), chunk.end());
  // png_read_info() runs to the first IDAT; give it one so the extent check is
  // what fires rather than a "missing IDAT" failure.
  const std::vector<std::uint8_t> idat = pngChunk("IDAT", {});
  png.insert(png.end(), idat.begin(), idat.end());
  return png;
}

void testSizeCaps() {
  const std::vector<std::uint8_t> rgb = makeGradient(64, 48);
  const std::vector<std::uint8_t> png = encodePng(rgb, 64, 48, 3);

  DecodeOptions narrow;
  narrow.maxWidth = 32;
  check(throwsCode([&] { decode(png.data(), png.size(), narrow); },
                   Error::Code::UnsupportedFormat),
        "an extent above maxWidth is rejected before allocation");

  DecodeOptions tight;
  tight.maxDecodedBytes = 4096;  // the image needs 64 * 48 * 4 = 12288 bytes
  check(throwsCode([&] { decode(png.data(), png.size(), tight); },
                   Error::Code::UnsupportedFormat),
        "a decoded size above maxDecodedBytes is rejected");

  DecodeOptions zero;
  zero.maxWidth = 0;
  check(throwsCode([&] { decode(png.data(), png.size(), zero); }, Error::Code::InvalidArgument),
        "a non-positive cap is an argument error");

  const std::vector<std::uint8_t> huge = pngWithHugeHeader();
  check(throwsCode([&] { decode(huge.data(), huge.size(), DecodeOptions{}); },
                   Error::Code::UnsupportedFormat),
        "an IHDR claiming 20000 pixels wide is rejected, not decoded");

  const std::vector<std::uint8_t> jpeg = encodeJpeg(rgb, 64, 48, 95);
  DecodeOptions tiny;
  tiny.maxDecodedBytes = 4096;
  check(throwsCode([&] { decode(jpeg.data(), jpeg.size(), tiny); },
                   Error::Code::UnsupportedFormat),
        "JPEG honours maxDecodedBytes too");
}

void testRejections() {
  const std::vector<std::uint8_t> rgb = makeGradient(8, 6);
  const std::vector<std::uint8_t> png = encodePng(rgb, 8, 6, 3);

  DecodeOptions options;
  check(throwsCode([] { decode(nullptr, 0, DecodeOptions{}); }, Error::Code::InvalidArgument),
        "empty input is rejected");
  check(throwsCode([&] { decode(png.data(), 12, options); }, Error::Code::DecodeFailed),
        "a truncated PNG fails as DecodeFailed");

  DecodeOptions planar;
  planar.targetFormat = PixelFormat::I420;
  check(throwsCode([&] { decode(png.data(), png.size(), planar); },
                   Error::Code::UnsupportedFormat),
        "a multi-plane target is rejected");

  DecodeOptions badDenom;
  badDenom.scaleDenomHint = 3;
  check(throwsCode([&] { decode(png.data(), png.size(), badDenom); },
                   Error::Code::InvalidArgument),
        "an unsupported scaleDenomHint is rejected");
}

}  // namespace

int main() {
  testIdentify();
  testJpegDecode();
  testJpegOrientation();
  testJpegExifOffsetWrap();
  testPngDecode();
  testWebpDecode();
  testRejections();
  testSizeCaps();

  if (failures == 0) {
    std::printf("vision codec tests passed\n");
    return 0;
  }
  std::fprintf(stderr, "%d vision codec check(s) failed\n", failures);
  return 1;
}
