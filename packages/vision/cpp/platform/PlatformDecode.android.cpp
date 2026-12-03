#include "nitro_onnx/vision/platform_decode.hpp"

#if defined(__ANDROID__)

#include <android/bitmap.h>
#include <android/imagedecoder.h>
#include <dlfcn.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>

#include "nitro_onnx/vision/error.hpp"

namespace nitro_onnx::vision {

namespace {

// AImageDecoder is API 30+, while the library ships to minSdk 23. Linking the
// symbols directly would make the whole .so unloadable on older devices, so they
// are resolved at runtime and a missing symbol simply means "no platform decoder".
struct DecoderApi {
  // Explicit signatures rather than decltype(&function): referring to an
  // __INTRODUCED_IN(30) symbol is an availability error at build time even when
  // the address is only taken, while a hand-written pointer is inert data.
  using CreateFromBuffer = int (*)(const void*, size_t, AImageDecoder**);
  using GetHeaderInfo = const AImageDecoderHeaderInfo* (*)(const AImageDecoder*);
  using HeaderWidth = std::int32_t (*)(const AImageDecoderHeaderInfo*);
  using HeaderHeight = std::int32_t (*)(const AImageDecoderHeaderInfo*);
  using SetFormat = int (*)(AImageDecoder*, std::int32_t);
  using SetUnpremultipliedRequired = int (*)(AImageDecoder*, bool);
  using MinimumStride = std::size_t (*)(AImageDecoder*);
  using DecodeImage = int (*)(AImageDecoder*, const void*, std::size_t, std::size_t);
  using Delete = void (*)(AImageDecoder*);

  CreateFromBuffer createFromBuffer = nullptr;
  GetHeaderInfo getHeaderInfo = nullptr;
  HeaderWidth headerWidth = nullptr;
  HeaderHeight headerHeight = nullptr;
  SetFormat setFormat = nullptr;
  SetUnpremultipliedRequired setUnpremultipliedRequired = nullptr;
  MinimumStride minimumStride = nullptr;
  DecodeImage decodeImage = nullptr;
  Delete destroy = nullptr;

  bool complete() const {
    return createFromBuffer != nullptr && getHeaderInfo != nullptr && headerWidth != nullptr &&
           headerHeight != nullptr && setFormat != nullptr &&
           setUnpremultipliedRequired != nullptr && minimumStride != nullptr &&
           decodeImage != nullptr && destroy != nullptr;
  }
};

const DecoderApi& decoderApi() {
  static DecoderApi api;
  static std::once_flag once;
  std::call_once(once, []() {
    void* library = dlopen("libandroid.so", RTLD_NOW | RTLD_LOCAL);
    if (library == nullptr) {
      return;
    }
    api.createFromBuffer = reinterpret_cast<DecoderApi::CreateFromBuffer>(
        dlsym(library, "AImageDecoder_createFromBuffer"));
    api.getHeaderInfo = reinterpret_cast<DecoderApi::GetHeaderInfo>(
        dlsym(library, "AImageDecoder_getHeaderInfo"));
    api.headerWidth = reinterpret_cast<DecoderApi::HeaderWidth>(
        dlsym(library, "AImageDecoderHeaderInfo_getWidth"));
    api.headerHeight = reinterpret_cast<DecoderApi::HeaderHeight>(
        dlsym(library, "AImageDecoderHeaderInfo_getHeight"));
    api.setFormat = reinterpret_cast<DecoderApi::SetFormat>(
        dlsym(library, "AImageDecoder_setAndroidBitmapFormat"));
    api.setUnpremultipliedRequired = reinterpret_cast<DecoderApi::SetUnpremultipliedRequired>(
        dlsym(library, "AImageDecoder_setUnpremultipliedRequired"));
    api.minimumStride = reinterpret_cast<DecoderApi::MinimumStride>(
        dlsym(library, "AImageDecoder_getMinimumStride"));
    api.decodeImage = reinterpret_cast<DecoderApi::DecodeImage>(
        dlsym(library, "AImageDecoder_decodeImage"));
    api.destroy = reinterpret_cast<DecoderApi::Delete>(dlsym(library, "AImageDecoder_delete"));
  });
  return api;
}

struct DecoderDeleter {
  void operator()(AImageDecoder* decoder) const {
    const DecoderApi& api = decoderApi();
    if (decoder != nullptr && api.destroy != nullptr) {
      api.destroy(decoder);
    }
  }
};

}  // namespace

bool platformDecodeAvailable() noexcept { return decoderApi().complete(); }

ImageBuffer decodePlatform(const std::uint8_t* bytes, std::size_t size,
                           const DecodeOptions& options) {
  const DecoderApi& api = decoderApi();
  if (!api.complete()) {
    throw Error(Error::Code::UnsupportedOperation,
                "decode: ImageDecoder is unavailable on this Android version");
  }
  if (bytes == nullptr || size == 0) {
    throw Error(Error::Code::InvalidArgument, "decode: empty input");
  }

  AImageDecoder* raw = nullptr;
  if (api.createFromBuffer(bytes, size, &raw) != ANDROID_IMAGE_DECODER_SUCCESS || raw == nullptr) {
    throw Error(Error::Code::DecodeFailed, "platform decode: unrecognised image data");
  }
  std::unique_ptr<AImageDecoder, DecoderDeleter> decoder(raw);

  const AImageDecoderHeaderInfo* header = api.getHeaderInfo(decoder.get());
  const std::int32_t width = api.headerWidth(header);
  const std::int32_t height = api.headerHeight(header);
  if (width <= 0 || height <= 0) {
    throw Error(Error::Code::DecodeFailed, "platform decode: image has no extent");
  }
  if (width > options.maxWidth || height > options.maxHeight) {
    throw Error(Error::Code::DecodeFailed,
                "platform decode: image exceeds maxWidth/maxHeight");
  }
  const std::size_t decodedBytes =
      static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 4;
  if (decodedBytes > options.maxDecodedBytes) {
    throw Error(Error::Code::DecodeFailed,
                "platform decode: image exceeds maxDecodedBytes");
  }

  if (api.setFormat(decoder.get(), ANDROID_BITMAP_FORMAT_RGBA_8888) !=
      ANDROID_IMAGE_DECODER_SUCCESS) {
    throw Error(Error::Code::UnsupportedOperation,
                "platform decode: RGBA8888 output is unsupported for this image");
  }
  // Vision stores straight alpha; Android's decoder premultiplies by default.
  api.setUnpremultipliedRequired(decoder.get(), true);

  ImageBuffer buffer = ImageBuffer::alloc(width, height, PixelFormat::RGBA8888);
  MutableImageView view = buffer.mutableView();
  const std::size_t rowBytes = view.planes[0].rowStride;
  const std::size_t minimum = api.minimumStride(decoder.get());
  if (rowBytes < minimum) {
    throw Error(Error::Code::Internal, "platform decode: row stride is too small");
  }
  if (api.decodeImage(decoder.get(), view.planes[0].data, rowBytes, view.planes[0].size) !=
      ANDROID_IMAGE_DECODER_SUCCESS) {
    throw Error(Error::Code::DecodeFailed, "platform decode: ImageDecoder rejected the stream");
  }

  // AImageDecoder does not rotate by EXIF today; callers that need the stored
  // orientation honoured should keep using the platform's own image pipeline.
  (void)options.orientation;
  return buffer;
}

}  // namespace nitro_onnx::vision

#endif  // __ANDROID__
