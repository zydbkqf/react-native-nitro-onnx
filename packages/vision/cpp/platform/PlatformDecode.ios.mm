#include "nitro_onnx/vision/platform_decode.hpp"

#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>

#include "internal/format_convert.hpp"
#include "nitro_onnx/vision/error.hpp"

namespace nitro_onnx::vision {

bool platformDecodeAvailable() noexcept { return true; }

ImageBuffer decodePlatform(const std::uint8_t* bytes, std::size_t size,
                           const DecodeOptions& options) {
  @autoreleasepool {
    if (bytes == nullptr || size == 0) {
      throw Error(Error::Code::InvalidArgument, "decode: empty input");
    }
    if (options.scaleDenomHint != 1) {
      throw Error(Error::Code::UnsupportedOperation,
                  "platform decode: scaleDenomHint is not supported");
    }
    const PixelFormatInfo targetInfo = describe(options.targetFormat);
    if (targetInfo.planeCount != 1 || targetInfo.planes[0].bytesPerComponent != 1) {
      throw Error(Error::Code::UnsupportedFormat,
                  "platform decode: targetFormat must be a single-plane 8-bit format");
    }

    NSData* data = [NSData dataWithBytes:bytes length:size];
    CGImageSourceRef source = CGImageSourceCreateWithData((__bridge CFDataRef)data, nullptr);
    if (source == nullptr) {
      throw Error(Error::Code::DecodeFailed, "platform decode: unrecognised image data");
    }

    // The declared extent is checked before any pixels are allocated: a header
    // claiming 100k x 100k must not reach a CGContext.
    CFDictionaryRef properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nullptr);
    std::int32_t declaredWidth = 0;
    std::int32_t declaredHeight = 0;
    std::int32_t exifOrientation = 1;
    if (properties != nullptr) {
      CFNumberRef width = static_cast<CFNumberRef>(
          CFDictionaryGetValue(properties, kCGImagePropertyPixelWidth));
      CFNumberRef height = static_cast<CFNumberRef>(
          CFDictionaryGetValue(properties, kCGImagePropertyPixelHeight));
      if (width != nullptr) {
        CFNumberGetValue(width, kCFNumberIntType, &declaredWidth);
      }
      if (height != nullptr) {
        CFNumberGetValue(height, kCFNumberIntType, &declaredHeight);
      }
      CFNumberRef orientation = static_cast<CFNumberRef>(
          CFDictionaryGetValue(properties, kCGImagePropertyOrientation));
      if (orientation != nullptr) {
        CFNumberGetValue(orientation, kCFNumberIntType, &exifOrientation);
      }
      CFRelease(properties);
    }
    if (declaredWidth <= 0 || declaredHeight <= 0) {
      CFRelease(source);
      throw Error(Error::Code::DecodeFailed, "platform decode: image has no extent");
    }
    // Limits apply to the extent the caller asked for: orientation 5-8 swaps
    // axes, so rejecting a 4000x3000 image under maxWidth 3500 would be wrong
    // when the rotated result is 3000x4000.
    const bool swapsAxes = exifOrientation >= 5 && exifOrientation <= 8;
    const std::int32_t outputWidth =
        options.orientation == Orientation::Apply && swapsAxes ? declaredHeight : declaredWidth;
    const std::int32_t outputHeight =
        options.orientation == Orientation::Apply && swapsAxes ? declaredWidth : declaredHeight;
    if (outputWidth > options.maxWidth || outputHeight > options.maxHeight) {
      CFRelease(source);
      throw Error(Error::Code::DecodeFailed,
                  "platform decode: image exceeds maxWidth/maxHeight");
    }
    const std::size_t decodedBytes =
        static_cast<std::size_t>(outputWidth) * static_cast<std::size_t>(outputHeight) * 4;
    if (decodedBytes > options.maxDecodedBytes) {
      CFRelease(source);
      throw Error(Error::Code::DecodeFailed,
                  "platform decode: image exceeds maxDecodedBytes");
    }

    // Apply uses a thumbnail with WithTransform so EXIF orientation is folded
    // into the draw. Ignore takes the source image directly: the caller asked
    // for the stored layout, and the rotated extent must not be substituted.
    CGImageRef image = nullptr;
    if (options.orientation == Orientation::Apply) {
      const int maxPixelSize = std::max(declaredWidth, declaredHeight);
      CFDictionaryRef thumbnailOptions = (__bridge CFDictionaryRef)@{
        (NSString*)kCGImageSourceCreateThumbnailFromImageAlways : @YES,
        (NSString*)kCGImageSourceCreateThumbnailWithTransform : @YES,
        (NSString*)kCGImageSourceThumbnailMaxPixelSize : @(maxPixelSize),
      };
      image = CGImageSourceCreateThumbnailAtIndex(source, 0, thumbnailOptions);
    } else {
      image = CGImageSourceCreateImageAtIndex(source, 0, nullptr);
    }
    CFRelease(source);
    if (image == nullptr) {
      throw Error(Error::Code::DecodeFailed, "platform decode: CGImage creation failed");
    }

    const std::int32_t width = static_cast<std::int32_t>(CGImageGetWidth(image));
    const std::int32_t height = static_cast<std::int32_t>(CGImageGetHeight(image));
    ImageBuffer buffer;
    try {
      buffer = ImageBuffer::alloc(width, height, PixelFormat::RGBA8888);
      MutableImageView view = buffer.mutableView();
      const std::size_t rowBytes = view.planes[0].rowStride;

      CGColorSpaceRef colorSpace = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
      CGContextRef context = CGBitmapContextCreate(
          view.planes[0].data, static_cast<size_t>(width), static_cast<size_t>(height), 8, rowBytes,
          colorSpace, kCGImageAlphaPremultipliedLast | kCGBitmapByteOrderDefault);
      CGColorSpaceRelease(colorSpace);
      if (context == nullptr) {
        throw Error(Error::Code::Internal, "platform decode: CGBitmapContext creation failed");
      }

      // ImageBuffer memory is uninitialised, and CGContextDrawImage blends
      // source-over rather than replacing pixels: without a clear, a semi-
      // transparent image is composited onto whatever the allocator returned
      // and its alpha changes. Clear to transparent black first.
      CGContextClearRect(context, CGRectMake(0, 0, width, height));

      // CGBitmapContext memory already starts at the top scanline, matching the
      // ImageBuffer; flipping the CTM here would store the image upside down.
      CGContextDrawImage(context, CGRectMake(0, 0, width, height), image);
      CGContextRelease(context);
      CGImageRelease(image);
    } catch (...) {
      CGImageRelease(image);
      throw;
    }

    // CGBitmapContext only supports premultiplied alpha, while the rest of the
    // pipeline and the Android decoder work in straight RGBA. Unpremultiply in
    // place so both platforms hand preprocess the same alpha association.
    MutableImageView outputView = buffer.mutableView();
    for (std::int32_t y = 0; y < height; ++y) {
      std::uint8_t* row = outputView.planes[0].data +
                          static_cast<std::size_t>(y) * outputView.planes[0].rowStride;
      for (std::int32_t x = 0; x < width; ++x) {
        std::uint8_t* pixel = row + static_cast<std::size_t>(x) * 4;
        const std::uint8_t alpha = pixel[3];
        if (alpha == 0) {
          pixel[0] = 0;
          pixel[1] = 0;
          pixel[2] = 0;
        } else if (alpha != 255) {
          for (int channel = 0; channel < 3; ++channel) {
            const int value = (static_cast<int>(pixel[channel]) * 255 + alpha / 2) / alpha;
            pixel[channel] = static_cast<std::uint8_t>(value > 255 ? 255 : value);
          }
        }
      }
    }

    // ImageIO only draws into a 32-bit premultiplied context, so every image
    // arrives as RGBA and targetFormat is a single native conversion pass.
    return internal::convertFromRgba(std::move(buffer), options.targetFormat);
  }
}

}  // namespace nitro_onnx::vision
