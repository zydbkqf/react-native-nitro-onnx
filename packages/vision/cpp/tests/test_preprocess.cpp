#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "nitro_onnx/vision/preprocess.hpp"
#include "nitro_onnx/vision/vision.hpp"

using namespace nitro_onnx::vision;

namespace {

int failures = 0;

void check(bool condition, const std::string& label) {
  if (!condition) {
    ++failures;
    std::fprintf(stderr, "FAIL: %s\n", label.c_str());
  }
}

bool near(int a, int b, int tolerance) { return std::abs(a - b) <= tolerance; }

ImageBuffer makeImage(std::int32_t width, std::int32_t height, PixelFormat format,
                      const std::vector<std::uint8_t>& pixels) {
  ImageBuffer buffer = ImageBuffer::alloc(width, height, format);
  auto view = buffer.mutableView();
  const auto& plane = view.planes[0];
  const std::int32_t channels = static_cast<std::int32_t>(plane.pixelStride);
  for (std::int32_t y = 0; y < height; ++y) {
    std::memcpy(plane.data + static_cast<std::size_t>(y) * plane.rowStride,
                pixels.data() + static_cast<std::size_t>(y) * width * channels,
                static_cast<std::size_t>(width) * channels);
  }
  return buffer;
}

std::uint8_t at(const ImageBuffer& image, std::int32_t x, std::int32_t y, std::int32_t channel) {
  const ImageView view = image.view();
  const auto& plane = view.planes[0];
  return plane.data[static_cast<std::size_t>(y) * plane.rowStride +
                     static_cast<std::size_t>(x) * plane.pixelStride + channel];
}

std::vector<std::uint8_t> solid(std::int32_t width, std::int32_t height, std::int32_t channels,
                                std::uint8_t value) {
  return std::vector<std::uint8_t>(static_cast<std::size_t>(width) * height * channels, value);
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

void testIdentity() {
  const std::int32_t width = 9;
  const std::int32_t height = 7;
  std::vector<std::uint8_t> pixels(static_cast<std::size_t>(width) * height * 3);
  for (std::size_t i = 0; i < pixels.size(); ++i) {
    pixels[i] = static_cast<std::uint8_t>(i * 7);
  }
  ImageBuffer source = makeImage(width, height, PixelFormat::RGB888, pixels);

  for (Interpolation interpolation :
       {Interpolation::Nearest, Interpolation::Bilinear, Interpolation::Area}) {
    PreprocessOptions options;
    options.outputWidth = width;
    options.outputHeight = height;
    options.interpolation = interpolation;
    options.outputFormat = PixelFormat::RGB888;
    PreprocessPlan plan = PreprocessPlan::compile(source.view(), options);
    ImageBuffer output = plan.apply(source.view());
    bool exact = true;
    for (std::int32_t y = 0; y < height && exact; ++y) {
      for (std::int32_t x = 0; x < width && exact; ++x) {
        for (std::int32_t c = 0; c < 3; ++c) {
          if (at(output, x, y, c) != pixels[(static_cast<std::size_t>(y) * width + x) * 3 + c]) {
            exact = false;
          }
        }
      }
    }
    check(exact, std::string("same-size resize is bit-exact: ") +
                     (interpolation == Interpolation::Nearest
                          ? "nearest"
                          : (interpolation == Interpolation::Bilinear ? "bilinear" : "area")));
  }
}

void testNearestUpscale() {
  std::vector<std::uint8_t> pixels = solid(4, 4, 3, 10);
  pixels[(0 * 4 + 0) * 3] = 200;
  ImageBuffer source = makeImage(4, 4, PixelFormat::RGB888, pixels);

  PreprocessOptions options;
  options.outputWidth = 8;
  options.outputHeight = 8;
  options.interpolation = Interpolation::Nearest;
  options.outputFormat = PixelFormat::RGB888;
  PreprocessPlan plan = PreprocessPlan::compile(source.view(), options);
  ImageBuffer output = plan.apply(source.view());

  check(at(output, 0, 0, 0) == 200, "nearest keeps the source origin value");
  check(at(output, 1, 1, 0) == 200, "nearest replicates into the second output pixel");
  check(at(output, 2, 0, 0) == 10, "nearest moves to the next source pixel at x=2");
}

void testAreaDownscale() {
  // 4x4 with a single bright block: a 2x2 area filter must average it.
  std::vector<std::uint8_t> pixels = solid(4, 4, 3, 0);
  const std::uint8_t left[2] = {40, 80};
  const std::uint8_t right[2] = {120, 200};
  for (std::int32_t y = 0; y < 2; ++y) {
    for (std::int32_t x = 0; x < 2; ++x) {
      pixels[(static_cast<std::size_t>(y) * 4 + x) * 3] = left[x];
      pixels[(static_cast<std::size_t>(y) * 4 + 2 + x) * 3] = right[x];
    }
  }
  ImageBuffer source = makeImage(4, 4, PixelFormat::RGB888, pixels);

  PreprocessOptions options;
  options.outputWidth = 2;
  options.outputHeight = 2;
  options.interpolation = Interpolation::Area;
  options.outputFormat = PixelFormat::RGB888;
  PreprocessPlan plan = PreprocessPlan::compile(source.view(), options);
  ImageBuffer output = plan.apply(source.view());

  check(at(output, 0, 0, 0) == 60, "area averages the first 2x2 block (40/80 over two rows)");
  check(at(output, 1, 0, 0) == 160, "area averages the second 2x2 block (120/200 over two rows)");
  check(at(output, 0, 1, 0) == 0, "area keeps empty blocks at zero");

  PreprocessOptions upscale = options;
  upscale.outputWidth = 8;
  upscale.outputHeight = 8;
  check(throwsCode([&] { PreprocessPlan::compile(source.view(), upscale); },
                   Error::Code::UnsupportedOperation),
        "area upsampling is rejected instead of degraded");
}

void testFitLetterbox() {
  ImageBuffer source =
      makeImage(1920, 1080, PixelFormat::RGB888, solid(1920, 1080, 3, 200));

  PreprocessOptions options;
  options.outputWidth = 640;
  options.outputHeight = 640;
  options.resizeMode = ResizeMode::Fit;
  options.interpolation = Interpolation::Nearest;
  options.outputFormat = PixelFormat::RGB888;
  PreprocessPlan plan = PreprocessPlan::compile(source.view(), options);

  const float* forward = plan.geometry().sourceToOutput();
  check(std::abs(forward[5] - 140.0f) < 0.5f, "fit padTop is 140 ((640 - 360) / 2)");

  ImageBuffer output = plan.apply(source.view());
  check(at(output, 0, 0, 0) == 0, "fit padding above the image is constant zero");
  check(at(output, 0, 139, 0) == 0, "the last padding row is still zero");
  check(at(output, 0, 140, 0) == 200, "the first image row starts at padTop");
  check(at(output, 0, 640 - 1 - 140, 0) == 200, "the image ends before the bottom padding");
  check(at(output, 0, 640 - 140, 0) == 0, "the bottom padding is zero");
}

void testFillCenterCrop() {
  // 1000x300 into 300x300: scale 1, so the centre crop is a pure x offset of 350.
  std::vector<std::uint8_t> pixels(static_cast<std::size_t>(1000) * 300 * 3);
  for (std::int32_t y = 0; y < 300; ++y) {
    for (std::int32_t x = 0; x < 1000; ++x) {
      pixels[(static_cast<std::size_t>(y) * 1000 + x) * 3] = static_cast<std::uint8_t>(x % 256);
    }
  }
  ImageBuffer source = makeImage(1000, 300, PixelFormat::RGB888, pixels);

  PreprocessOptions options;
  options.outputWidth = 300;
  options.outputHeight = 300;
  options.resizeMode = ResizeMode::Fill;
  options.interpolation = Interpolation::Bilinear;
  options.outputFormat = PixelFormat::RGB888;
  PreprocessPlan plan = PreprocessPlan::compile(source.view(), options);

  ImageBuffer output = plan.apply(source.view());
  check(at(output, 0, 0, 0) == 94, "fill starts at source x = 350 (350 % 256 = 94)");
  check(at(output, 299, 0, 0) == 137, "fill ends at source x = 649 (649 - 512 = 137)");
}

void testChannelConversion() {
  std::vector<std::uint8_t> pixels(2 * 2 * 3);
  for (std::size_t i = 0; i < 4; ++i) {
    pixels[i * 3 + 0] = 200;
    pixels[i * 3 + 1] = 100;
    pixels[i * 3 + 2] = 50;
  }
  ImageBuffer source = makeImage(2, 2, PixelFormat::RGB888, pixels);

  PreprocessOptions bgr;
  bgr.outputWidth = 2;
  bgr.outputHeight = 2;
  bgr.outputFormat = PixelFormat::BGR888;
  bgr.interpolation = Interpolation::Nearest;
  PreprocessPlan bgrPlan = PreprocessPlan::compile(source.view(), bgr);
  ImageBuffer bgrImage = bgrPlan.apply(source.view());
  check(at(bgrImage, 0, 0, 0) == 50 && at(bgrImage, 0, 0, 1) == 100 && at(bgrImage, 0, 0, 2) == 200,
        "BGR output swaps red and blue");

  PreprocessOptions gray = bgr;
  gray.outputFormat = PixelFormat::Gray8;
  PreprocessPlan grayPlan = PreprocessPlan::compile(source.view(), gray);
  ImageBuffer grayImage = grayPlan.apply(source.view());
  const int luma = static_cast<int>(std::round(0.299 * 200 + 0.587 * 100 + 0.114 * 50));
  check(near(at(grayImage, 0, 0, 0), luma, 1), "gray output uses BT.601 luma weights");
}

void testAlphaModes() {
  // Straight RGBA source, alpha dropped: colours pass through untouched.
  std::vector<std::uint8_t> pixels(2 * 2 * 4);
  for (std::size_t i = 0; i < 4; ++i) {
    pixels[i * 4 + 0] = 200;
    pixels[i * 4 + 1] = 100;
    pixels[i * 4 + 2] = 50;
    pixels[i * 4 + 3] = 128;
  }
  ImageBuffer source = makeImage(2, 2, PixelFormat::RGBA8888, pixels);

  PreprocessOptions drop;
  drop.outputWidth = 2;
  drop.outputHeight = 2;
  drop.interpolation = Interpolation::Nearest;
  drop.outputFormat = PixelFormat::RGB888;
  drop.alphaMode = AlphaMode::Drop;
  PreprocessPlan dropPlan = PreprocessPlan::compile(source.view(), drop);
  ImageBuffer dropped = dropPlan.apply(source.view());
  check(at(dropped, 0, 0, 0) == 200 && at(dropped, 0, 0, 2) == 50,
        "straight alpha dropped keeps the stored colours");

  // Premultiplied source: stored 100 with alpha 128 means 200 straight.
  std::vector<std::uint8_t> premul(2 * 2 * 4);
  for (std::size_t i = 0; i < 4; ++i) {
    premul[i * 4 + 0] = 100;
    premul[i * 4 + 1] = 50;
    premul[i * 4 + 2] = 25;
    premul[i * 4 + 3] = 128;
  }
  ImageBuffer premulSource = makeImage(2, 2, PixelFormat::RGBA8888, premul);
  PreprocessOptions premulDrop = drop;
  premulDrop.alphaAssociation = AlphaAssociation::Premultiplied;
  PreprocessPlan premulPlan = PreprocessPlan::compile(premulSource.view(), premulDrop);
  ImageBuffer unpremultiplied = premulPlan.apply(premulSource.view());
  check(near(at(unpremultiplied, 0, 0, 0), 199, 1), "premultiplied + drop unpremultiplies before writing");
  check(at(unpremultiplied, 0, 0, 1) == 100, "the green channel is restored too");

  // Straight -> premultiplied output.
  PreprocessOptions multiply = drop;
  multiply.outputFormat = PixelFormat::RGBA8888;
  multiply.alphaMode = AlphaMode::Premultiply;
  PreprocessPlan multiplyPlan = PreprocessPlan::compile(source.view(), multiply);
  ImageBuffer multiplied = multiplyPlan.apply(source.view());
  check(near(at(multiplied, 0, 0, 0), 100, 1) && at(multiplied, 0, 0, 3) == 128,
        "premultiply multiplies RGB by alpha and keeps alpha");
}

void testArbitraryView() {
  // Same pixels, but the source view starts at an offset inside a bigger buffer
  // and every row has padding. The result must be identical to a tight copy.
  std::vector<std::uint8_t> pixels(6 * 5 * 3);
  for (std::size_t i = 0; i < pixels.size(); ++i) {
    pixels[i] = static_cast<std::uint8_t>((i * 3) % 251);
  }
  ImageBuffer tight = makeImage(6, 5, PixelFormat::RGB888, pixels);

  const std::size_t rowStride = 6 * 3 + 40;
  std::vector<std::uint8_t> padded(rowStride * 5 + 64, 0xEE);
  for (std::int32_t y = 0; y < 5; ++y) {
    std::memcpy(padded.data() + 16 + static_cast<std::size_t>(y) * rowStride,
                pixels.data() + static_cast<std::size_t>(y) * 18, 18);
  }
  ImageView paddedView = tight.view();
  paddedView.planes[0].data = padded.data() + 16;
  paddedView.planes[0].rowStride = rowStride;
  paddedView.planes[0].size = rowStride * 5;

  PreprocessOptions options;
  options.outputWidth = 4;
  options.outputHeight = 3;
  options.interpolation = Interpolation::Bilinear;
  options.outputFormat = PixelFormat::RGB888;
  PreprocessPlan plan = PreprocessPlan::compile(tight.view(), options);
  ImageBuffer fromTight = plan.apply(tight.view());
  ImageBuffer fromPadded = plan.apply(paddedView);

  bool identical = true;
  for (std::int32_t y = 0; y < 3 && identical; ++y) {
    for (std::int32_t x = 0; x < 4 && identical; ++x) {
      for (std::int32_t c = 0; c < 3; ++c) {
        if (at(fromTight, x, y, c) != at(fromPadded, x, y, c)) {
          identical = false;
        }
      }
    }
  }
  check(identical, "a padded view processes exactly like a tight copy");
}

void testRejections() {
  ImageBuffer source = makeImage(8, 6, PixelFormat::RGB888, solid(8, 6, 3, 7));

  PreprocessOptions base;
  base.outputWidth = 4;
  base.outputHeight = 4;

  PreprocessOptions badCrop = base;
  badCrop.crop = BoxF{20.0f, 0.0f, 30.0f, 10.0f};
  check(throwsCode([&] { PreprocessPlan::compile(source.view(), badCrop); },
                   Error::Code::InvalidArgument),
        "a crop outside the image is rejected");

  PreprocessOptions badMean = base;
  badMean.normalize.meanNormalized = {0.485f};
  badMean.normalize.stdNormalized = {0.229f};
  check(throwsCode([&] { PreprocessPlan::compile(source.view(), badMean); },
                   Error::Code::InvalidArgument),
        "mean/std length must match the output channel count");

  PreprocessOptions dropToAlpha = base;
  dropToAlpha.outputFormat = PixelFormat::RGBA8888;
  dropToAlpha.alphaMode = AlphaMode::Drop;
  check(throwsCode([&] { PreprocessPlan::compile(source.view(), dropToAlpha); },
                   Error::Code::InvalidArgument),
        "dropping alpha into an alpha-bearing format is rejected");

  PreprocessOptions badScale = base;
  badScale.normalize.meanNormalized = {0, 0, 0};
  badScale.normalize.stdNormalized = {1, 0, 1};
  check(throwsCode([&] { PreprocessPlan::compile(source.view(), badScale); },
                   Error::Code::InvalidArgument),
        "a zero std is rejected at compile");

  PreprocessPlan plan = PreprocessPlan::compile(source.view(), base);
  ImageBuffer wrongFormat = ImageBuffer::alloc(4, 4, PixelFormat::BGR888);
  check(throwsCode([&] { plan.apply(source.view(), wrongFormat); }, Error::Code::InvalidArgument),
        "a destination with the wrong format is rejected");

  ImageView wrongSource = source.view();
  wrongSource.planes[0].width = 7;
  check(throwsCode([&] { plan.apply(wrongSource); }, Error::Code::InvalidArgument),
        "a source view whose extent differs from compile is rejected");
}

void testDescribe() {
  ImageBuffer source = makeImage(16, 8, PixelFormat::RGB888, solid(16, 8, 3, 1));
  PreprocessOptions options;
  options.outputWidth = 8;
  options.outputHeight = 8;
  options.resizeMode = ResizeMode::Fit;
  PreprocessPlan plan = PreprocessPlan::compile(source.view(), options);
  const std::string text = plan.describe();
  check(text.find("16x8") != std::string::npos, "describe starts with the input extent");
  check(text.find("8x8") != std::string::npos, "describe mentions the output extent");
  check(plan.output().shape.size() == 4, "output shape is a rank-4 tensor");
  check(plan.output().shape[1] == 3, "NCHW shape puts the channel count second");
}

void testTensorLayoutAndNormalize() {
  // 2x1 RGB: (10,20,30) then (40,50,60).
  std::vector<std::uint8_t> pixels = {10, 20, 30, 40, 50, 60};
  ImageBuffer source = makeImage(2, 1, PixelFormat::RGB888, pixels);

  PreprocessOptions options;
  options.outputWidth = 2;
  options.outputHeight = 1;
  options.interpolation = Interpolation::Nearest;
  options.outputFormat = PixelFormat::RGB888;
  PreprocessPlan plan = PreprocessPlan::compile(source.view(), options);
  TensorBuffer tensor = plan.applyToTensor(source.view());

  check(tensor.dtype() == nitro_onnx::core::DType::Float32, "tensor dtype is Float32");
  check(tensor.shape() == std::vector<std::int64_t>({1, 3, 1, 2}), "NCHW shape is 1x3x1x2");
  check(tensor.byteSize() == 6 * sizeof(float), "byte size matches the element count");

  const float* values = static_cast<const float*>(tensor.data());
  check(std::fabs(values[0] - 10.0f / 255.0f) < 1e-6f, "channel 0 holds red / 255");
  check(std::fabs(values[1] - 40.0f / 255.0f) < 1e-6f, "channel 0 second pixel");
  check(std::fabs(values[2] - 20.0f / 255.0f) < 1e-6f, "channel 1 starts at H*W offset");
  check(std::fabs(values[5] - 60.0f / 255.0f) < 1e-6f, "channel 2 last pixel");

  // ImageNet normalisation: y = (x/255 - mean) / std.
  PreprocessOptions stat = options;
  stat.normalize.meanNormalized = {0.485f, 0.456f, 0.406f};
  stat.normalize.stdNormalized = {0.229f, 0.224f, 0.225f};
  PreprocessPlan statPlan = PreprocessPlan::compile(source.view(), stat);
  TensorBuffer statTensor = statPlan.applyToTensor(source.view());
  const float* statValues = static_cast<const float*>(statTensor.data());
  const float expected = (10.0f / 255.0f - 0.485f) / 0.229f;
  check(std::fabs(statValues[0] - expected) < 1e-6f, "mean/std follow the post-scale domain");

  // NHWC: the pixel becomes contiguous.
  PreprocessOptions nhwc = stat;
  nhwc.layout = TensorLayout::NHWC;
  PreprocessPlan nhwcPlan = PreprocessPlan::compile(source.view(), nhwc);
  TensorBuffer nhwcTensor = nhwcPlan.applyToTensor(source.view());
  check(nhwcTensor.shape() == std::vector<std::int64_t>({1, 1, 2, 3}), "NHWC shape is 1x1x2x3");
  const float* nhwcValues = static_cast<const float*>(nhwcTensor.data());
  const float expectedSecond = (40.0f / 255.0f - 0.485f) / 0.229f;
  check(std::fabs(nhwcValues[3] - expectedSecond) < 1e-6f,
        "NHWC keeps the three channels adjacent");
  check(std::fabs(nhwcValues[4] - (50.0f / 255.0f - 0.456f) / 0.224f) < 1e-6f,
        "NHWC green follows red in the same pixel");

  // BGR output puts blue in channel 0.
  PreprocessOptions bgr = options;
  bgr.outputFormat = PixelFormat::BGR888;
  PreprocessPlan bgrPlan = PreprocessPlan::compile(source.view(), bgr);
  TensorBuffer bgrTensor = bgrPlan.applyToTensor(source.view());
  const float* bgrValues = static_cast<const float*>(bgrTensor.data());
  check(std::fabs(bgrValues[0] - 30.0f / 255.0f) < 1e-6f,
        "a BGR plan writes blue into tensor channel 0");

  // Caller-owned tensor validation.
  TensorBuffer wrongShape = TensorBuffer::alloc({1, 3, 1, 3});
  check(throwsCode([&] { plan.applyToTensor(source.view(), wrongShape); },
                   Error::Code::InvalidArgument),
        "a tensor with the wrong shape is rejected");
  TensorBuffer wrongType = TensorBuffer::alloc({1, 3, 1, 2}, nitro_onnx::core::DType::Float16);
  check(throwsCode([&] { plan.applyToTensor(source.view(), wrongType); },
                   Error::Code::InvalidArgument),
        "a tensor with the wrong dtype is rejected");

  TensorBuffer reusable = TensorBuffer::alloc({1, 3, 1, 2});
  plan.applyToTensor(source.view(), reusable);
  check(std::fabs(static_cast<const float*>(reusable.data())[0] - 10.0f / 255.0f) < 1e-6f,
        "a caller-owned tensor receives the same values");
}

void fillPlane(ImageBuffer& image, std::uint8_t plane, std::uint8_t value, std::int32_t u,
               std::int32_t v, bool interleaved) {
  auto view = image.mutableView();
  auto& target = view.planes[plane];
  for (std::int32_t y = 0; y < target.height; ++y) {
    std::uint8_t* row = target.data + static_cast<std::size_t>(y) * target.rowStride;
    for (std::int32_t x = 0; x < target.width; ++x) {
      std::uint8_t* pixel = row + static_cast<std::size_t>(x) * target.pixelStride;
      if (!interleaved) {
        pixel[0] = value;
      } else {
        pixel[0] = static_cast<std::uint8_t>(u);
        pixel[1] = static_cast<std::uint8_t>(v);
      }
    }
  }
}

void testYuvConversion() {
  // I420 2x2, neutral chroma: BT.601 limited luma = (100 - 16) * 1.164 = 97.8.
  ImageBuffer i420 = ImageBuffer::alloc(2, 2, PixelFormat::I420);
  auto yuvView = i420.mutableView();
  for (std::int32_t y = 0; y < 2; ++y) {
    std::uint8_t* row = yuvView.planes[0].data + static_cast<std::size_t>(y) * yuvView.planes[0].rowStride;
    row[0] = 100;
    row[1] = 100;
  }
  fillPlane(i420, 1, 128, 0, 0, false);
  fillPlane(i420, 2, 128, 0, 0, false);

  PreprocessOptions options;
  options.outputWidth = 2;
  options.outputHeight = 2;
  options.interpolation = Interpolation::Nearest;
  options.outputFormat = PixelFormat::RGB888;
  options.colorMatrix = YuvMatrix{ColorSpace::BT601, ColorRange::Limited};
  PreprocessPlan plan = PreprocessPlan::compile(i420.view(), options);
  ImageBuffer rgb = plan.apply(i420.view());
  check(at(rgb, 0, 0, 0) == 98 && at(rgb, 0, 0, 1) == 98 && at(rgb, 0, 0, 2) == 98,
        "neutral I420 becomes mid grey");

  // One coloured sample: Y=200, U=100, V=150.
  ImageBuffer colour = ImageBuffer::alloc(2, 2, PixelFormat::I420);
  auto colourView = colour.mutableView();
  for (std::int32_t y = 0; y < 2; ++y) {
    std::uint8_t* row = colourView.planes[0].data + static_cast<std::size_t>(y) * colourView.planes[0].rowStride;
    row[0] = 200;
    row[1] = 200;
  }
  fillPlane(colour, 1, 100, 0, 0, false);
  fillPlane(colour, 2, 150, 0, 0, false);
  ImageBuffer coloured = plan.apply(colour.view());
  const float luma = (200.0f - 16.0f) * 1.164f;
  check(near(at(coloured, 0, 0, 0), static_cast<int>(std::round(luma + 1.596f * 22.0f)), 1),
        "red follows 1.596 * (V - 128)");
  check(near(at(coloured, 0, 0, 1),
             static_cast<int>(std::round(luma - 0.813f * 22.0f - 0.391f * -28.0f)), 1),
        "green follows the BT.601 G coefficients");
  check(near(at(coloured, 0, 0, 2), static_cast<int>(std::round(luma + 2.018f * -28.0f)), 1),
        "blue follows 2.018 * (U - 128)");

  // NV12 and NV21 carry the same chroma in the opposite order and must agree.
  ImageBuffer nv12 = ImageBuffer::alloc(2, 2, PixelFormat::NV12);
  ImageBuffer nv21 = ImageBuffer::alloc(2, 2, PixelFormat::NV21);
  auto nv12View = nv12.mutableView();
  auto nv21View = nv21.mutableView();
  for (std::int32_t y = 0; y < 2; ++y) {
    std::uint8_t* row12 = nv12View.planes[0].data + static_cast<std::size_t>(y) * nv12View.planes[0].rowStride;
    std::uint8_t* row21 = nv21View.planes[0].data + static_cast<std::size_t>(y) * nv21View.planes[0].rowStride;
    row12[0] = row21[0] = 200;
    row12[1] = row21[1] = 200;
  }
  fillPlane(nv12, 1, 0, 100, 150, true);   // U then V
  fillPlane(nv21, 1, 0, 150, 100, true);   // V then U
  PreprocessPlan nv12Plan = PreprocessPlan::compile(nv12.view(), options);
  PreprocessPlan nv21Plan = PreprocessPlan::compile(nv21.view(), options);
  ImageBuffer fromNv12 = nv12Plan.apply(nv12.view());
  ImageBuffer fromNv21 = nv21Plan.apply(nv21.view());
  check(at(fromNv12, 0, 0, 0) == at(fromNv21, 0, 0, 0) && at(fromNv12, 0, 0, 2) == at(fromNv21, 0, 0, 2),
        "NV12 and NV21 with swapped chroma bytes decode identically");

  // Odd extent: 3x3 luma must request a 2x2 chroma plane.
  ImageBuffer odd = ImageBuffer::alloc(3, 3, PixelFormat::I420);
  auto oddView = odd.mutableView();
  check(oddView.planes[1].width == 2 && oddView.planes[1].height == 2,
        "odd luma rounds chroma up to 2x2");

  // The matrix is mandatory for a subsampled source.
  PreprocessOptions missingMatrix = options;
  missingMatrix.colorMatrix.reset();
  check(throwsCode([&] { PreprocessPlan::compile(i420.view(), missingMatrix); },
                   Error::Code::InvalidArgument),
        "a subsampled source without colorMatrix is rejected");

  PreprocessOptions downscale = options;
  downscale.outputWidth = 1;
  downscale.outputHeight = 1;
  downscale.interpolation = Interpolation::Area;
  PreprocessPlan shrink = PreprocessPlan::compile(colour.view(), downscale);
  ImageBuffer small = shrink.apply(colour.view());
  check(small.width() == 1 && small.height() == 1, "a YUV source resizes through the RGB stage");
}

void testTensorByteSize() {
  ImageBuffer source = ImageBuffer::alloc(320, 200, PixelFormat::RGB888);
  PreprocessOptions options;
  options.outputWidth = 640;
  options.outputHeight = 640;
  options.outputFormat = PixelFormat::RGB888;
  options.interpolation = Interpolation::Nearest;

  PreprocessPlan nchw = PreprocessPlan::compile(source.view(), options);
  const std::size_t elements = 640ULL * 640ULL * 3ULL;
  check(nchw.output().byteSize == elements * sizeof(float),
        "byteSize describes the Float32 tensor, not the 8-bit image");
  check(nchw.output().dtype == nitro_onnx::core::DType::Float32, "tensor dtype is Float32");

  TensorBuffer tensor = TensorBuffer::alloc(nchw.output().shape, nchw.output().dtype);
  check(tensor.byteSize() == nchw.output().byteSize,
        "alloc(shape, dtype) agrees with output().byteSize");

  options.layout = TensorLayout::NHWC;
  PreprocessPlan nhwc = PreprocessPlan::compile(source.view(), options);
  check(nhwc.output().byteSize == nchw.output().byteSize, "layout does not change the byte count");
}

void testTensorZeroShape() {
  TensorBuffer scalar = TensorBuffer::alloc({});
  check(!scalar.empty() && scalar.byteSize() == sizeof(float),
        "an empty shape is a rank-0 scalar, not an error");
  check(throwsCode([] { TensorBuffer::alloc({1, 0, 4}); }, Error::Code::InvalidArgument),
        "a zero extent is rejected");
  TensorBuffer scratch;
  check(scratch.empty() && scratch.data() == nullptr, "a default tensor is empty");
}

}  // namespace

int main() {
  testIdentity();
  testNearestUpscale();
  testAreaDownscale();
  testFitLetterbox();
  testFillCenterCrop();
  testChannelConversion();
  testAlphaModes();
  testArbitraryView();
  testRejections();
  testDescribe();
  testTensorLayoutAndNormalize();
  testTensorZeroShape();
  testTensorByteSize();
  testYuvConversion();

  if (failures == 0) {
    std::printf("vision preprocess tests passed\n");
    return 0;
  }
  std::fprintf(stderr, "%d vision preprocess check(s) failed\n", failures);
  return 1;
}
