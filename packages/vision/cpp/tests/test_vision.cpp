#include "internal/format_convert.hpp"
#include "nitro_onnx/vision/vision.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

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

bool near(float a, float b, float tolerance) { return std::fabs(a - b) <= tolerance; }

void testFormatConversion() {
  const std::uint8_t pixels[3][4] = {{10, 20, 30, 40}, {100, 150, 200, 250}, {5, 6, 7, 0}};
  auto makeRgba = [&pixels]() {
    ImageBuffer rgba = ImageBuffer::alloc(3, 1, PixelFormat::RGBA8888);
    MutableImageView view = rgba.mutableView();
    for (int x = 0; x < 3; ++x) {
      for (int channel = 0; channel < 4; ++channel) {
        view.planes[0].data[static_cast<std::size_t>(x) * 4 + channel] = pixels[x][channel];
      }
    }
    return rgba;
  };

  ImageBuffer same = internal::convertFromRgba(makeRgba(), PixelFormat::RGBA8888);
  check(same.format() == PixelFormat::RGBA8888, "RGBA target returns without conversion");

  ImageBuffer bgra = internal::convertFromRgba(makeRgba(), PixelFormat::BGRA8888);
  ImageView bgraView = bgra.view();
  check(bgraView.planes[0].data[0] == 30 && bgraView.planes[0].data[1] == 20 &&
            bgraView.planes[0].data[2] == 10 && bgraView.planes[0].data[3] == 40,
        "BGRA swaps red and blue");

  ImageBuffer rgb = internal::convertFromRgba(makeRgba(), PixelFormat::RGB888);
  ImageView rgbView = rgb.view();
  check(rgbView.planes[0].data[3] == 100 && rgbView.planes[0].data[4] == 150 &&
            rgbView.planes[0].data[5] == 200,
        "RGB drops alpha and keeps channel order");

  ImageBuffer gray = internal::convertFromRgba(makeRgba(), PixelFormat::Gray8);
  ImageView grayView = gray.view();
  check(grayView.planes[0].data[1] == ((76 * 100 + 150 * 150 + 30 * 200) >> 8),
        "Gray uses BT.601 weights");
}

std::size_t alignUpRef(std::size_t value, std::size_t alignment) {
  return (value + alignment - 1) / alignment * alignment;
}

// ---- format description -----------------------------------------------------

void testPixelFormatDescription() {
  const PixelFormatInfo gray = describe(PixelFormat::Gray8);
  check(gray.planeCount == 1 && gray.channels == 1, "Gray8 plane/channel count");
  check(bytesPerSample(gray.planes[0]) == 1, "Gray8 bytes per sample");
  check(!isSubsampled(gray), "Gray8 is not subsampled");

  const PixelFormatInfo rgb = describe(PixelFormat::RGB888);
  check(rgb.planeCount == 1 && rgb.channels == 3, "RGB888 plane/channel count");
  check(bytesPerSample(rgb.planes[0]) == 3, "RGB888 bytes per sample");

  const PixelFormatInfo bgr = describe(PixelFormat::BGR888);
  check(bytesPerSample(bgr.planes[0]) == 3, "BGR888 shares RGB888 storage layout");

  const PixelFormatInfo rgba = describe(PixelFormat::RGBA8888);
  check(rgba.channels == 4 && bytesPerSample(rgba.planes[0]) == 4, "RGBA8888 layout");

  const PixelFormatInfo bgra = describe(PixelFormat::BGRA8888);
  check(bytesPerSample(bgra.planes[0]) == 4, "BGRA8888 shares RGBA8888 storage layout");

  const PixelFormatInfo i420 = describe(PixelFormat::I420);
  check(i420.planeCount == 3 && i420.channels == 3, "I420 plane/channel count");
  check(i420.planes[1].subsampleX == 2 && i420.planes[1].subsampleY == 2, "I420 chroma subsampling");
  check(isSubsampled(i420), "I420 is subsampled");

  const PixelFormatInfo nv12 = describe(PixelFormat::NV12);
  check(nv12.planeCount == 2 && nv12.channels == 3, "NV12 plane/channel count");
  check(nv12.planes[1].components == 2 && bytesPerSample(nv12.planes[1]) == 2,
        "NV12 interleaved UV sample is two bytes");

  const PixelFormatInfo nv21 = describe(PixelFormat::NV21);
  check(nv21.planes[1].components == 2, "NV21 shares the NV12 plane layout");

  const PixelFormatInfo unknown = describe(PixelFormat::Unknown);
  check(unknown.planeCount == 0, "Unknown has no planes");
  check(!isSupported(PixelFormat::Unknown), "Unknown is unsupported");
  check(isSupported(PixelFormat::NV21), "NV21 is supported");

  check(std::string(toString(PixelFormat::BGRA8888)) == "BGRA8888", "format toString");
}

void testPlaneExtent() {
  const PixelFormatInfo i420 = describe(PixelFormat::I420);
  std::int32_t width = 0;
  std::int32_t height = 0;

  check(planeExtent(i420, 1081, 777, 0, &width, &height), "I420 luma extent is accepted");
  check(width == 1081 && height == 777, "I420 luma keeps the logical extent");

  check(planeExtent(i420, 1081, 777, 1, &width, &height), "I420 chroma extent is accepted");
  check(width == 541 && height == 389, "odd I420 chroma rounds up");

  check(!planeExtent(i420, 1081, 777, 3, &width, &height), "out-of-range plane index is rejected");
  check(!planeExtent(i420, 0, 777, 0, &width, &height), "zero width is rejected");
  check(!planeExtent(i420, 1081, 777, 0, nullptr, &height), "null output is rejected");

  const PixelFormatInfo nv12 = describe(PixelFormat::NV12);
  check(planeExtent(nv12, 101, 99, 1, &width, &height), "NV12 chroma extent is accepted");
  check(width == 51 && height == 50, "NV12 odd chroma rounds up");

  const PixelFormatInfo gray = describe(PixelFormat::Gray8);
  check(planeExtent(gray, 2147483647, 2147483647, 0, &width, &height),
        "largest logical extent does not overflow");
  check(width == 2147483647 && height == 2147483647, "largest logical extent is preserved");
}

// ---- views ------------------------------------------------------------------

static_assert(std::is_trivially_copyable_v<ImageView>, "ImageView stays trivially copyable");
static_assert(std::is_trivially_copyable_v<MutableImageView>,
              "MutableImageView stays trivially copyable");
static_assert(std::is_same_v<decltype(std::declval<const ImageBuffer&>().view()), ImageView>,
              "a const buffer only produces a read-only view");
static_assert(std::is_same_v<decltype(std::declval<ImageBuffer&>().mutableView()),
                             MutableImageView>,
              "a mutable buffer produces a writable view by value");

void testViewValidation() {
  std::vector<std::uint8_t> storage(100 * 50, 0);
  ImageView view;
  view.width = 100;
  view.height = 50;
  view.format = PixelFormat::Gray8;
  view.planeCount = 1;
  view.planes[0] = {storage.data(), storage.size(), 100, 1, 100, 50};
  check(checkView(view).ok(), "a tight gray view is valid");

  ImageView badStride = view;
  badStride.planes[0].rowStride = 99;
  const ViewCheck strideCheck = checkView(badStride);
  check(!strideCheck.ok() && strideCheck.issue == ViewIssue::RowStride, "short rowStride is rejected");
  check(std::string(toString(strideCheck.issue)) == "RowStride", "issue toString");

  ImageView badPixelStride = view;
  badPixelStride.planes[0].pixelStride = 2;
  check(checkView(badPixelStride).issue == ViewIssue::PixelStride,
        "pixelStride must equal components * bytesPerComponent");

  ImageView badSize = view;
  badSize.planes[0].size = storage.size() - 1;
  check(checkView(badSize).issue == ViewIssue::BufferSize, "a short plane is rejected");

  ImageView nullData = view;
  nullData.planes[0].data = nullptr;
  check(checkView(nullData).issue == ViewIssue::NullData, "a null plane is rejected");

  ImageView badExtent = view;
  badExtent.planes[0].width = 101;
  check(checkView(badExtent).issue == ViewIssue::PlaneExtent, "plane extent must match the format");

  ImageView badPlaneCount = view;
  badPlaneCount.planeCount = 2;
  check(checkView(badPlaneCount).issue == ViewIssue::PlaneCount, "plane count must match the format");

  ImageView zeroExtent = view;
  zeroExtent.width = 0;
  check(checkView(zeroExtent).issue == ViewIssue::Extent, "zero logical extent is rejected");

  check(checkView(ImageView{}).issue == ViewIssue::UnknownFormat,
        "a default view is rejected as UnknownFormat");

  MutableImageView mutableView;
  mutableView.width = 4;
  mutableView.height = 2;
  mutableView.format = PixelFormat::RGBA8888;
  mutableView.planeCount = 1;
  std::vector<std::uint8_t> rgba(4 * 2 * 4, 0);
  mutableView.planes[0] = {rgba.data(), rgba.size(), 16, 4, 4, 2};
  check(checkView(mutableView).ok(), "the writable view is validated by the same rules");
  const ImageView asConst = mutableView.constView();
  check(asConst.planes[0].data == rgba.data(), "constView keeps the data pointer");
  check(asConst.width == 4 && asConst.format == PixelFormat::RGBA8888,
        "constView keeps the descriptors");
}

// ---- buffers ----------------------------------------------------------------

void testAlloc() {
  ImageBuffer gray = ImageBuffer::alloc(3, 2, PixelFormat::Gray8, 1);
  check(!gray.empty(), "alloc produces a non-empty buffer");
  check(gray.width() == 3 && gray.height() == 2, "alloc keeps the extent");
  check(gray.format() == PixelFormat::Gray8, "alloc keeps the format");
  const ImageView grayView = gray.view();
  check(grayView.planes[0].rowStride == 3, "alignment 1 yields a tight rowStride");
  check(grayView.planes[0].size == 6, "alignment 1 yields a tight plane size");
  check(checkView(grayView).ok(), "allocated view validates");

  ImageBuffer i420 = ImageBuffer::alloc(1081, 777, PixelFormat::I420, 64);
  const ImageView yuv = i420.view();
  check(yuv.planeCount == 3, "I420 allocates three planes");
  check(yuv.planes[0].width == 1081 && yuv.planes[0].height == 777, "luma plane extent");
  check(yuv.planes[1].width == 541 && yuv.planes[1].height == 389, "chroma plane extent");
  check(yuv.planes[0].rowStride == alignUpRef(1081, 64), "luma rowStride is aligned");
  check(yuv.planes[1].rowStride == alignUpRef(541, 64), "chroma rowStride is aligned");
  check(yuv.planes[0].rowStride != 1081, "aligned stride is not width * bpp");
  check(yuv.planes[1].size == yuv.planes[1].rowStride * 389, "plane size covers every row");
  check(checkView(yuv).ok(), "multi-plane allocation validates");
  check(yuv.planes[1].data > yuv.planes[0].data, "chroma lives after luma");

  ImageBuffer rgba = ImageBuffer::alloc(5, 3, PixelFormat::RGBA8888, 32);
  const ImageView rgbaView = rgba.view();
  check(rgbaView.planes[0].rowStride == 32, "20 bytes align up to 32");
  check(checkView(rgbaView).ok(), "RGBA allocation validates");

  check(throwsCode([] { ImageBuffer::alloc(1, 1, PixelFormat::Unknown); },
                   Error::Code::UnsupportedFormat),
        "alloc rejects an unknown format");
  check(throwsCode([] { ImageBuffer::alloc(0, 1, PixelFormat::Gray8); },
                   Error::Code::InvalidArgument),
        "alloc rejects a zero extent");
  check(throwsCode([] { ImageBuffer::alloc(1, 1, PixelFormat::Gray8, 3); },
                   Error::Code::InvalidArgument),
        "alloc rejects a non power-of-two alignment");
  check(throwsCode([] { ImageBuffer::alloc(1, 1, PixelFormat::Gray8, 0); },
                   Error::Code::InvalidArgument),
        "alloc rejects a zero alignment");
  check(throwsCode(
            [] {
              ImageBuffer::alloc(2147483647, 2147483647, PixelFormat::RGBA8888);
            },
            Error::Code::OutOfMemory),
        "alloc rejects an image nobody can hold");
}

void testAdopt() {
  // NV12 from two independent allocations, the shape Android gives us.
  std::vector<std::uint8_t> luma(100 * 50, 7);
  std::vector<std::uint8_t> chroma(50 * 25 * 2, 9);
  ImageView view;
  view.width = 100;
  view.height = 50;
  view.format = PixelFormat::NV12;
  view.planeCount = 2;
  view.planes[0] = {luma.data(), luma.size(), 100, 1, 100, 50};
  view.planes[1] = {chroma.data(), chroma.size(), 100, 2, 50, 25};

  auto owner = std::make_shared<int>(0);
  ImageBuffer buffer = ImageBuffer::adopt(view, owner);
  check(!buffer.empty(), "adopt produces a non-empty buffer");
  check(checkView(buffer.view()).ok(), "adopted view validates");
  check(buffer.mutableView().planes[1].data == chroma.data(), "adopt keeps the plane pointer");
  check(buffer.mutableView().planes[1].data[0] == 9, "adopt does not copy pixels");

  check(throwsCode([&] { ImageBuffer::adopt(view, nullptr); }, Error::Code::InvalidArgument),
        "adopt rejects an empty owner");

  ImageView badPlane = view;
  badPlane.planes[1].width = 51;
  check(throwsCode([&] { ImageBuffer::adopt(badPlane, owner); }, Error::Code::InvalidArgument),
        "adopt rejects a plane extent that disagrees with the format");

  ImageView shortStride = view;
  shortStride.planes[1].rowStride = 99;
  check(throwsCode([&] { ImageBuffer::adopt(shortStride, owner); }, Error::Code::InvalidArgument),
        "adopt rejects a short rowStride");

  // Single-block shorthand for a packed format.
  std::vector<std::uint8_t> rgb(4 * 2 * 3, 3);
  ImageBuffer packed = ImageBuffer::adopt(rgb.data(), rgb.size(), 4, 2, PixelFormat::RGB888, owner);
  check(checkView(packed.view()).ok(), "single-block adopt validates");
  check(packed.view().planes[0].rowStride == 12, "single-block adopt assumes a tight stride");

  check(throwsCode([&] { ImageBuffer::adopt(rgb.data(), rgb.size() - 1, 4, 2,
                                            PixelFormat::RGB888, owner); },
                   Error::Code::InvalidArgument),
        "single-block adopt rejects a short buffer");
  check(throwsCode([&] { ImageBuffer::adopt(rgb.data(), rgb.size(), 4, 2, PixelFormat::I420,
                                            owner); },
                   Error::Code::UnsupportedFormat),
        "single-block adopt refuses multi-plane formats");
}

// ---- geometry ---------------------------------------------------------------

void testGeometry() {
  const ImageGeometry identity;
  const PointF point = identity.mapPointToSource({0.5f, 0.5f});
  check(near(point.x, 0.5f, 1e-6f) && near(point.y, 0.5f, 1e-6f),
        "default geometry is the identity");

  check(throwsCode([] { ImageGeometry::fromAffine(2, 2, 1, 1, 0.0f, 1.0f, 0, 0); },
                   Error::Code::InvalidArgument),
        "geometry rejects a zero scale");
  check(throwsCode([] { ImageGeometry::fromAffine(2, 2, 1, 1, 1.0f, -1.0f, 0, 0); },
                   Error::Code::InvalidArgument),
        "geometry rejects a negative scale");
  check(throwsCode(
            [] {
              ImageGeometry::fromAffine(2, 2, 1, 1, 1.0f, 1.0f,
                                        std::numeric_limits<float>::infinity(), 0);
            },
            Error::Code::InvalidArgument),
        "geometry rejects a non-finite translation");
  check(throwsCode([] { ImageGeometry::fromAffine(0, 2, 1, 1, 1.0f, 1.0f, 0, 0); },
                   Error::Code::InvalidArgument),
        "geometry rejects a zero extent");

  // Letterbox: 1920x1080 into 640x640, scale 1/3, newH 360, padTop 140.
  const ImageGeometry fit =
      ImageGeometry::fromAffine(1920, 1080, 640, 640, 640.0f / 1920.0f, 360.0f / 1080.0f, 0.0f,
                                140.0f);
  const PointF topLeft = fit.mapPointToOutput({0.0f, 0.0f});
  check(near(topLeft.x, 0.0f, 1e-4f) && near(topLeft.y, 140.0f, 1e-4f),
        "letterbox maps the source origin onto the padded area");
  const BoxF sourceBox = fit.mapBoxToSource({0.0f, 140.0f, 640.0f, 500.0f});
  check(near(sourceBox.x0, 0.0f, 1e-3f) && near(sourceBox.y0, 0.0f, 1e-3f),
        "letterbox recovers the content origin");
  check(near(sourceBox.x1, 1920.0f, 1e-3f) && near(sourceBox.y1, 1080.0f, 1e-3f),
        "letterbox recovers the content extent");

  // Fill: 1000x500 into 300x300. scale 0.6, newW 600, cropX0 150 in *scaled*
  // space. The output origin therefore sits at source x = 150 / 0.6 = 250, not
  // at 150: a crop offset is not a source coordinate until it is divided by the
  // scale, which is exactly the mistake this assertion pins down.
  const ImageGeometry fill =
      ImageGeometry::fromAffine(1000, 500, 300, 300, 600.0f / 1000.0f, 300.0f / 500.0f, -150.0f,
                                0.0f);
  const PointF fillOrigin = fill.mapPointToSource({0.0f, 0.0f});
  check(near(fillOrigin.x, 250.0f, 1e-4f) && near(fillOrigin.y, 0.0f, 1e-4f),
        "fill maps the output origin onto the source-space crop offset");

  bool roundTripHolds = true;
  for (int i = 1; i <= 500; ++i) {
    const PointF source{static_cast<float>(i) * 1.37f, static_cast<float>(i) * 0.91f};
    const PointF back = fit.mapPointToSource(fit.mapPointToOutput(source));
    if (!near(back.x, source.x, 0.5f) || !near(back.y, source.y, 0.5f)) {
      roundTripHolds = false;
      break;
    }
  }
  check(roundTripHolds, "geometry round trip stays under half a pixel");

  const BoxF ordered = ImageGeometry::fromAffine(100, 100, 200, 200, 2.0f, 2.0f, 0, 0)
                           .mapBoxToOutput({50, 60, 10, 20});
  check(ordered.x0 == 20 && ordered.x1 == 100, "mapBoxToOutput orders the corners");
  check(ordered.y0 == 40 && ordered.y1 == 120, "mapBoxToOutput orders the corners vertically");

  check(!fit.describe().empty(), "describe produces a line");
}

}  // namespace

int main() {
  testPixelFormatDescription();
  testPlaneExtent();
  testViewValidation();
  testFormatConversion();
  testAlloc();
  testAdopt();
  testGeometry();

  if (failures == 0) {
    std::printf("vision tests passed\n");
    return 0;
  }
  std::fprintf(stderr, "%d vision check(s) failed\n", failures);
  return 1;
}
