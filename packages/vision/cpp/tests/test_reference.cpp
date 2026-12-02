#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <thread>
#include <vector>

#include "internal/allocation_probe.hpp"
#include "internal/scalar_reference.hpp"
#include "nitro_onnx/vision/preprocess.hpp"
#include "nitro_onnx/vision/vision.hpp"

using namespace nitro_onnx::vision;
using namespace nitro_onnx::vision::internal;

namespace {

int failures = 0;

void check(bool condition, const std::string& label) {
  if (!condition) {
    ++failures;
    std::fprintf(stderr, "FAIL: %s\n", label.c_str());
  }
}

bool nearly(float actual, float expected, float tolerance) {
  return std::fabs(actual - expected) <= tolerance;
}

// Fills every plane pixel by pixel, honouring the padded strides the allocator
// hands out. Wrong stride handling shows up as a shifted image, which the
// analytic cases below would then flag.
ImageBuffer makePacked(std::int32_t width, std::int32_t height, PixelFormat format,
                       const std::function<std::uint8_t(std::int32_t, std::int32_t, int)>& fill) {
  ImageBuffer buffer = ImageBuffer::alloc(width, height, format);
  auto view = buffer.mutableView();
  const auto& plane = view.planes[0];
  for (std::int32_t y = 0; y < height; ++y) {
    for (std::int32_t x = 0; x < width; ++x) {
      std::uint8_t* pixel = plane.data + static_cast<std::size_t>(y) * plane.rowStride +
                            static_cast<std::size_t>(x) * plane.pixelStride;
      for (std::int32_t c = 0; c < static_cast<std::int32_t>(plane.pixelStride); ++c) {
        pixel[c] = fill(x, y, c);
      }
    }
  }
  return buffer;
}

ImageBuffer makeYuv(std::int32_t width, std::int32_t height, PixelFormat format,
                    const std::function<std::uint8_t(std::int32_t, std::int32_t)>& luma,
                    const std::function<std::uint8_t(std::int32_t, std::int32_t)>& u,
                    const std::function<std::uint8_t(std::int32_t, std::int32_t)>& v) {
  ImageBuffer buffer = ImageBuffer::alloc(width, height, format);
  auto view = buffer.mutableView();

  const auto& yPlane = view.planes[0];
  for (std::int32_t y = 0; y < height; ++y) {
    for (std::int32_t x = 0; x < width; ++x) {
      yPlane.data[static_cast<std::size_t>(y) * yPlane.rowStride +
                  static_cast<std::size_t>(x) * yPlane.pixelStride] = luma(x, y);
    }
  }

  const auto& planeA = view.planes[1];
  const std::int32_t chromaWidth = planeA.width;
  const std::int32_t chromaHeight = planeA.height;
  if (format == PixelFormat::I420) {
    const auto& planeB = view.planes[2];
    for (std::int32_t y = 0; y < chromaHeight; ++y) {
      for (std::int32_t x = 0; x < chromaWidth; ++x) {
        planeA.data[static_cast<std::size_t>(y) * planeA.rowStride +
                    static_cast<std::size_t>(x) * planeA.pixelStride] = u(x, y);
        planeB.data[static_cast<std::size_t>(y) * planeB.rowStride +
                    static_cast<std::size_t>(x) * planeB.pixelStride] = v(x, y);
      }
    }
  } else {
    const std::uint8_t uOffset = format == PixelFormat::NV12 ? 0 : 1;
    const std::uint8_t vOffset = format == PixelFormat::NV12 ? 1 : 0;
    for (std::int32_t y = 0; y < chromaHeight; ++y) {
      for (std::int32_t x = 0; x < chromaWidth; ++x) {
        std::uint8_t* pair = planeA.data + static_cast<std::size_t>(y) * planeA.rowStride +
                             static_cast<std::size_t>(x) * planeA.pixelStride;
        pair[uOffset] = u(x, y);
        pair[vOffset] = v(x, y);
      }
    }
  }
  return buffer;
}

ReferenceOptions baseOptions(std::int32_t width, std::int32_t height) {
  ReferenceOptions options;
  options.roi = {0.0f, 0.0f, static_cast<float>(width), static_cast<float>(height)};
  options.outputWidth = width;
  options.outputHeight = height;
  options.interpolation = Interpolation::Bilinear;
  return options;
}

float tensorAt(const TensorBuffer& tensor, std::int32_t channel, std::int32_t x, std::int32_t y,
               std::int32_t width, std::int32_t height, bool nchw) {
  const float* data = static_cast<const float*>(tensor.data());
  const std::size_t index = nchw
                                ? (static_cast<std::size_t>(channel) * height + y) * width + x
                                : (static_cast<std::size_t>(y) * width + x) * 3 + channel;
  return data[index];
}

// ---- analytic case 1: a constant image survives any resample unchanged -------
void solidColourIsExact() {
  ImageBuffer image = makePacked(8, 8, PixelFormat::RGB888, [](std::int32_t, std::int32_t, int c) {
    return static_cast<std::uint8_t>(c == 0 ? 17 : (c == 1 ? 128 : 233));
  });

  ReferenceOptions options = baseOptions(8, 8);
  options.outputWidth = 5;
  options.outputHeight = 3;
  const TensorBuffer tensor = referenceToTensor(image.view(), options);

  for (std::int32_t y = 0; y < 3; ++y) {
    for (std::int32_t x = 0; x < 5; ++x) {
      check(nearly(tensorAt(tensor, 0, x, y, 5, 3, true), 17.0f / 255.0f, 1e-6f),
            "solid red channel");
      check(nearly(tensorAt(tensor, 1, x, y, 5, 3, true), 128.0f / 255.0f, 1e-6f),
            "solid green channel");
      check(nearly(tensorAt(tensor, 2, x, y, 5, 3, true), 233.0f / 255.0f, 1e-6f),
            "solid blue channel");
    }
  }
}

// ---- analytic case 2: BGRA is read in storage order, not as RGBA ------------
void bgraStorageOrder() {
  ImageBuffer image = makePacked(4, 4, PixelFormat::BGRA8888,
                                 [](std::int32_t, std::int32_t, int c) {
                                   // Storage is B, G, R, A.
                                   return static_cast<std::uint8_t>(
                                       c == 0 ? 10 : (c == 1 ? 20 : (c == 2 ? 30 : 255)));
                                 });
  const TensorBuffer tensor = referenceToTensor(image.view(), baseOptions(4, 4));
  check(nearly(tensorAt(tensor, 0, 0, 0, 4, 4, true), 30.0f / 255.0f, 1e-6f), "BGRA red");
  check(nearly(tensorAt(tensor, 1, 0, 0, 4, 4, true), 20.0f / 255.0f, 1e-6f), "BGRA green");
  check(nearly(tensorAt(tensor, 2, 0, 0, 4, 4, true), 10.0f / 255.0f, 1e-6f), "BGRA blue");
}

// ---- analytic case 3: a step edge lands where the mapping says it does ------
void stepEdgePosition() {
  ImageBuffer image = makePacked(8, 1, PixelFormat::Gray8, [](std::int32_t x, std::int32_t, int) {
    return static_cast<std::uint8_t>(x < 4 ? 0 : 255);
  });

  ReferenceOptions options = baseOptions(8, 1);
  options.outputWidth = 4;
  options.outputHeight = 1;
  const TensorBuffer tensor = referenceToTensor(image.view(), options);

  // Downscaling 8 -> 4 with bilinear samples at luma 1, 3, 5, 7; the first two
  // stay on the black side and the last two on the white side.
  check(nearly(tensorAt(tensor, 0, 0, 0, 4, 1, true), 0.0f, 1e-6f), "step: left black");
  check(nearly(tensorAt(tensor, 0, 1, 0, 4, 1, true), 0.0f, 1e-6f), "step: second black");
  check(nearly(tensorAt(tensor, 0, 2, 0, 4, 1, true), 1.0f, 1e-6f), "step: third white");
  check(nearly(tensorAt(tensor, 0, 3, 0, 4, 1, true), 1.0f, 1e-6f), "step: right white");
}

// ---- analytic case 4: solid YUV converts to one known RGB value ------------
void solidYuvConversion() {
  ImageBuffer image = makeYuv(4, 4, PixelFormat::I420, [](std::int32_t, std::int32_t) { return 126; },
                              [](std::int32_t, std::int32_t) { return 128; },
                              [](std::int32_t, std::int32_t) { return 128; });

  ReferenceOptions options = baseOptions(4, 4);
  options.hasYuv = true;
  options.yuv = {ColorSpace::BT601, ColorRange::Limited, ChromaSiting::Centered};
  const TensorBuffer tensor = referenceToTensor(image.view(), options);

  // Neutral chroma: every channel is (126 - 16) * 255/219.
  const float expected = (126.0f - 16.0f) * (255.0f / 219.0f) / 255.0f;
  for (int c = 0; c < 3; ++c) {
    check(nearly(tensorAt(tensor, c, 1, 1, 4, 4, true), expected, 2e-6f), "solid yuv channel");
  }
}

// ---- analytic case 5: siting is a live parameter, not a comment ------------
// Chroma alternates between 0 and 255 along the horizontal axis; luma is flat.
// Moving the chroma sample by half a luma pixel must change the output.
void chromaSitingChangesChroma() {
  auto uAt = [](std::int32_t x, std::int32_t) {
    return static_cast<std::uint8_t>(x == 0 ? 0 : 255);
  };

  ImageBuffer image = makeYuv(4, 4, PixelFormat::I420, [](std::int32_t, std::int32_t) { return 128; },
                              uAt, [](std::int32_t, std::int32_t) { return 128; });

  ReferenceOptions options = baseOptions(4, 4);
  options.hasYuv = true;

  options.yuv = {ColorSpace::BT601, ColorRange::Limited, ChromaSiting::LeftAligned};
  const TensorBuffer left = referenceToTensor(image.view(), options);

  options.yuv = {ColorSpace::BT601, ColorRange::Limited, ChromaSiting::Centered};
  const TensorBuffer centered = referenceToTensor(image.view(), options);

  // Column 2 is the discriminator: left-aligned samples chroma column 1 almost
  // fully (bilinear weight 0.75, so U = 191), centred sits exactly between the
  // two chroma columns (U = 127.5). Column 0 and column 1 differ only by a
  // fraction of a chroma step, which is exactly why a visual check never finds
  // a siting bug.
  const float leftBlue2 = tensorAt(left, 2, 2, 0, 4, 4, true);
  const float centeredBlue2 = tensorAt(centered, 2, 2, 0, 4, 4, true);
  check(std::fabs(leftBlue2 - centeredBlue2) > 0.3f, "siting changes chroma sampling");
  check(nearly(leftBlue2, 1.0f, 0.02f), "left-aligned reads chroma column 1");
  check(nearly(centeredBlue2, 0.5075f, 0.02f), "centred reads between chroma columns");

  float totalDifference = 0.0f;
  for (std::int32_t y = 0; y < 4; ++y) {
    for (std::int32_t x = 0; x < 4; ++x) {
      totalDifference += std::fabs(tensorAt(left, 1, x, y, 4, 4, true) -
                                   tensorAt(centered, 1, x, y, 4, 4, true));
    }
  }
  check(totalDifference > 0.5f, "siting changes the image as a whole");
}

// ---- analytic case 6: odd dimensions keep chroma at ceil(W/2), ceil(H/2) ---
void oddDimensions() {
  const PixelFormatInfo info = describe(PixelFormat::I420);
  std::int32_t chromaWidth = 0;
  std::int32_t chromaHeight = 0;
  check(planeExtent(info, 500, 375, 1, &chromaWidth, &chromaHeight), "odd extent resolves");
  check(chromaWidth == 250 && chromaHeight == 188, "4:2:0 chroma uses ceil for odd height");

  ImageBuffer image = makeYuv(500, 375, PixelFormat::I420,
                              [](std::int32_t x, std::int32_t y) {
                                return static_cast<std::uint8_t>((x + y) % 200 + 20);
                              },
                              [](std::int32_t, std::int32_t) { return 128; },
                              [](std::int32_t, std::int32_t) { return 128; });

  ReferenceOptions options = baseOptions(500, 375);
  options.hasYuv = true;
  options.yuv = {ColorSpace::BT709, ColorRange::Limited, ChromaSiting::LeftAligned};
  options.outputWidth = 224;
  options.outputHeight = 224;
  const TensorBuffer tensor = referenceToTensor(image.view(), options);

  const float* data = static_cast<const float*>(tensor.data());
  bool finite = true;
  for (std::size_t i = 0; i < 3 * 224 * 224; ++i) {
    finite = finite && std::isfinite(data[i]);
  }
  check(finite, "odd 500x375 I420 produces finite tensor values");
  check(tensor.shape() == std::vector<std::int64_t>({1, 3, 224, 224}), "odd case shape");
}

// ---- analytic case 7: area downscaling of a constant image is exact --------
void areaOfConstantIsExact() {
  ImageBuffer image = makePacked(64, 48, PixelFormat::RGB888,
                                 [](std::int32_t, std::int32_t, int c) {
                                   return static_cast<std::uint8_t>(c == 0 ? 40 : (c == 1 ? 80 : 120));
                                 });
  ReferenceOptions options = baseOptions(64, 48);
  options.outputWidth = 17;   // deliberately not a divisor of 64
  options.outputHeight = 13;
  options.interpolation = Interpolation::Area;
  const TensorBuffer tensor = referenceToTensor(image.view(), options);

  check(nearly(tensorAt(tensor, 0, 8, 6, 17, 13, true), 40.0f / 255.0f, 1e-5f), "area red");
  check(nearly(tensorAt(tensor, 1, 8, 6, 17, 13, true), 80.0f / 255.0f, 1e-5f), "area green");
  check(nearly(tensorAt(tensor, 2, 8, 6, 17, 13, true), 120.0f / 255.0f, 1e-5f), "area blue");
}

// ---- A-grade check: the reference and the P1 plan agree where quantisation
// cancels, i.e. on constant images. Elsewhere they differ by up to 1 LSB, which
// is the B-grade contract.
void referenceAgreesWithPlanOnConstantImage() {
  ImageBuffer image = makePacked(16, 16, PixelFormat::RGBA8888,
                                 [](std::int32_t, std::int32_t, int c) {
                                   return static_cast<std::uint8_t>(
                                       c == 0 ? 64 : (c == 1 ? 128 : (c == 2 ? 192 : 255)));
                                 });

  PreprocessOptions planOptions;
  planOptions.resizeMode = ResizeMode::Stretch;
  planOptions.outputWidth = 8;
  planOptions.outputHeight = 8;
  planOptions.outputFormat = PixelFormat::RGB888;
  planOptions.interpolation = Interpolation::Bilinear;
  planOptions.layout = TensorLayout::NCHW;
  planOptions.normalize.scale = 1.0f / 255.0f;
  planOptions.normalize.meanNormalized = {0.0f, 0.0f, 0.0f};
  planOptions.normalize.stdNormalized = {1.0f, 1.0f, 1.0f};
  const PreprocessPlan plan = PreprocessPlan::compile(image.view(), planOptions);

  ReferenceOptions referenceOptions;
  referenceOptions.roi = {0.0f, 0.0f, 16.0f, 16.0f};
  referenceOptions.outputWidth = 8;
  referenceOptions.outputHeight = 8;
  referenceOptions.interpolation = Interpolation::Bilinear;
  referenceOptions.layout = TensorLayout::NCHW;
  referenceOptions.normalise = true;
  referenceOptions.scale = 1.0f / 255.0f;
  referenceOptions.mean = {0.0f, 0.0f, 0.0f};
  referenceOptions.stddev = {1.0f, 1.0f, 1.0f};
  const TensorBuffer referenceTensor = referenceToTensor(image.view(), referenceOptions);
  const TensorBuffer planTensor = plan.applyToTensor(image.view());

  const float* a = static_cast<const float*>(referenceTensor.data());
  const float* b = static_cast<const float*>(planTensor.data());
  float worst = 0.0f;
  for (std::size_t i = 0; i < 3 * 8 * 8; ++i) {
    worst = std::max(worst, std::fabs(a[i] - b[i]));
  }
  check(worst <= 1e-6f, "reference and plan agree on a constant image");
}

// ---- chroma mapping is pinned independently of the sampling code ----------
void chromaOffsetConvention() {
  float dx = 0.0f;
  float dy = 0.0f;
  referenceChromaOffsets(PixelFormat::I420, ChromaSiting::LeftAligned, &dx, &dy);
  check(nearly(dx, 0.0f, 1e-6f) && nearly(dy, 0.5f, 1e-6f), "4:2:0 left-aligned offsets");
  referenceChromaOffsets(PixelFormat::NV12, ChromaSiting::Centered, &dx, &dy);
  check(nearly(dx, 0.5f, 1e-6f) && nearly(dy, 0.5f, 1e-6f), "4:2:0 centred offsets");
  referenceChromaOffsets(PixelFormat::RGB888, ChromaSiting::Centered, &dx, &dy);
  check(nearly(dx, 0.0f, 1e-6f) && nearly(dy, 0.0f, 1e-6f), "4:4:4 has no offset");
}

// ---- layout: NHWC writes the same values in the other order --------------
void layoutOrder() {
  ImageBuffer image = makePacked(4, 4, PixelFormat::RGB888, [](std::int32_t, std::int32_t, int c) {
    return static_cast<std::uint8_t>(c == 0 ? 10 : (c == 1 ? 20 : 30));
  });
  ReferenceOptions options = baseOptions(4, 4);
  options.layout = TensorLayout::NHWC;
  const TensorBuffer tensor = referenceToTensor(image.view(), options);
  check(nearly(tensorAt(tensor, 0, 2, 3, 4, 4, false), 10.0f / 255.0f, 1e-6f), "NHWC red");
  check(nearly(tensorAt(tensor, 2, 2, 3, 4, 4, false), 30.0f / 255.0f, 1e-6f), "NHWC blue");
}


// ---- P2-C1: the fused kernel and the reference must agree on sampling ------
// Both compute the same continuous coordinate and the same taps; only the
// accumulation order can differ, so the A-grade bound applies.
void fusedMatchesReference() {
  ImageBuffer image = makePacked(37, 23, PixelFormat::RGB888,
                                 [](std::int32_t x, std::int32_t y, int c) {
                                   return static_cast<std::uint8_t>((x * 13 + y * 7 + c * 29) & 0xFF);
                                 });

  struct Case {
    Interpolation interpolation;
    TensorLayout layout;
    bool normalise;
    bool crop;
    std::int32_t width;
    std::int32_t height;
  };
  const Case cases[] = {
      {Interpolation::Bilinear, TensorLayout::NCHW, false, false, 19, 11},
      {Interpolation::Bilinear, TensorLayout::NCHW, true, false, 19, 11},
      {Interpolation::Bilinear, TensorLayout::NHWC, true, true, 15, 9},
      {Interpolation::Nearest, TensorLayout::NHWC, true, false, 19, 11},
      {Interpolation::Area, TensorLayout::NCHW, true, false, 11, 7},
      {Interpolation::Area, TensorLayout::NHWC, false, false, 11, 7},
  };

  for (const Case& testCase : cases) {
    PreprocessOptions planOptions;
    planOptions.resizeMode = ResizeMode::Stretch;
    planOptions.outputWidth = testCase.width;
    planOptions.outputHeight = testCase.height;
    planOptions.outputFormat = PixelFormat::RGB888;
    planOptions.interpolation = testCase.interpolation;
    planOptions.layout = testCase.layout;
    planOptions.normalize.scale = 1.0f / 255.0f;
    if (testCase.normalise) {
      planOptions.normalize.meanNormalized = {0.485f, 0.456f, 0.406f};
      planOptions.normalize.stdNormalized = {0.229f, 0.224f, 0.225f};
    }
    if (testCase.crop) {
      planOptions.crop = BoxF{3.25f, 2.5f, 34.0f, 21.5f};
    }

    ReferenceOptions referenceOptions;
    referenceOptions.roi = testCase.crop ? BoxF{3.25f, 2.5f, 34.0f, 21.5f}
                                         : BoxF{0.0f, 0.0f, 37.0f, 23.0f};
    referenceOptions.outputWidth = testCase.width;
    referenceOptions.outputHeight = testCase.height;
    referenceOptions.interpolation = testCase.interpolation;
    referenceOptions.layout = testCase.layout;
    referenceOptions.normalise = testCase.normalise;
    referenceOptions.scale = 1.0f / 255.0f;
    if (testCase.normalise) {
      referenceOptions.mean = {0.485f, 0.456f, 0.406f};
      referenceOptions.stddev = {0.229f, 0.224f, 0.225f};
    }

    const PreprocessPlan plan = PreprocessPlan::compile(image.view(), planOptions);
    const TensorBuffer fused = plan.applyToTensor(image.view());
    const TensorBuffer reference = referenceToTensor(image.view(), referenceOptions);

    const float* a = static_cast<const float*>(fused.data());
    const float* b = static_cast<const float*>(reference.data());
    const std::size_t elements = static_cast<std::size_t>(testCase.width) * testCase.height * 3;
    float worst = 0.0f;
    for (std::size_t i = 0; i < elements; ++i) {
      worst = std::max(worst, std::fabs(a[i] - b[i]));
    }
    // 1e-6 is only reachable when both translation units agree on instruction
    // selection. The reference is built with -ffp-contract=off while the
    // production kernel may use FMA contraction, which changes the rounding of
    // the sample coordinate itself (see dev/p2-0-baseline.md §2.2).
    check(worst <= 1e-5f, "fused matches reference");
  }
}

// ---- Fit letterbox: padding holds the normalised value of pixel 0 ---------
void fusedFitPadding() {
  ImageBuffer image = makePacked(40, 30, PixelFormat::RGB888,
                                 [](std::int32_t x, std::int32_t y, int c) {
                                   return static_cast<std::uint8_t>((x * 5 + y * 3 + c * 11) & 0xFF);
                                 });

  PreprocessOptions planOptions;
  planOptions.resizeMode = ResizeMode::Fit;
  planOptions.outputWidth = 16;
  planOptions.outputHeight = 16;
  planOptions.outputFormat = PixelFormat::RGB888;
  planOptions.interpolation = Interpolation::Bilinear;
  planOptions.normalize.scale = 1.0f / 255.0f;
  planOptions.normalize.meanNormalized = {0.0f, 0.0f, 0.0f};
  planOptions.normalize.stdNormalized = {1.0f, 1.0f, 1.0f};
  const PreprocessPlan plan = PreprocessPlan::compile(image.view(), planOptions);

  // 40x30 into 16x16: scale 0.4, realized 16x12, padTop 2.
  check(plan.output().width == 16 && plan.output().height == 16, "fit output extent");
  const TensorBuffer tensor = plan.applyToTensor(image.view());
  const float* data = static_cast<const float*>(tensor.data());

  for (std::int32_t x = 0; x < 16; ++x) {
    for (std::int32_t c = 0; c < 3; ++c) {
      const float padding = data[(static_cast<std::size_t>(c) * 16 + 0) * 16 + x];
      check(nearly(padding, 0.0f, 1e-6f), "fit padding is normalised pixel 0");
    }
  }

  // The realized band must match the reference sampling of the same region.
  ReferenceOptions referenceOptions;
  referenceOptions.roi = {0.0f, 0.0f, 40.0f, 30.0f};
  referenceOptions.outputWidth = 16;
  referenceOptions.outputHeight = 12;
  referenceOptions.scale = 1.0f / 255.0f;
  const TensorBuffer reference = referenceToTensor(image.view(), referenceOptions);
  const float* referenceData = static_cast<const float*>(reference.data());
  float worst = 0.0f;
  for (std::int32_t y = 2; y < 14; ++y) {
    for (std::int32_t x = 0; x < 16; ++x) {
      for (std::int32_t c = 0; c < 3; ++c) {
        const float fusedValue = data[(static_cast<std::size_t>(c) * 16 + y) * 16 + x];
        const float referenceValue =
            referenceData[(static_cast<std::size_t>(c) * 12 + (y - 2)) * 16 + x];
        worst = std::max(worst, std::fabs(fusedValue - referenceValue));
      }
    }
  }
  check(worst <= 1e-5f, "fit realized band matches reference");
}

// ---- letterbox pad value: both paths, per-channel normalisation ------------
// The bars used to be a hard 0 in pixel space, which is not the value a YOLO
// model was trained on (114). What matters is not that some pixel changed but
// that each channel carries (pad * scale - mean_c) / stddev_c: with ImageNet
// mean/std the three channels produce three different numbers from one byte.
void letterboxPadValue() {
  ImageBuffer image = makePacked(40, 30, PixelFormat::RGB888,
                                 [](std::int32_t x, std::int32_t y, int c) {
                                   return static_cast<std::uint8_t>((x * 7 + y * 5 + c * 23) & 0xFF);
                                 });

  PreprocessOptions planOptions;
  planOptions.resizeMode = ResizeMode::Fit;
  planOptions.outputWidth = 16;
  planOptions.outputHeight = 16;
  planOptions.outputFormat = PixelFormat::RGB888;
  planOptions.padValue = 114;
  planOptions.normalize.scale = 1.0f / 255.0f;
  planOptions.normalize.meanNormalized = {0.485f, 0.456f, 0.406f};
  planOptions.normalize.stdNormalized = {0.229f, 0.224f, 0.225f};
  const PreprocessPlan plan = PreprocessPlan::compile(image.view(), planOptions);
  check(plan.output().width == 16 && plan.output().height == 16, "letterbox output extent");

  // Fused path: pad rows are the normalised pad byte, channel by channel.
  const TensorBuffer fused = plan.applyToTensor(image.view());
  const float* fusedData = static_cast<const float*>(fused.data());
  const float expected[3] = {
      (114.0f * (1.0f / 255.0f) - 0.485f) / 0.229f,
      (114.0f * (1.0f / 255.0f) - 0.456f) / 0.224f,
      (114.0f * (1.0f / 255.0f) - 0.406f) / 0.225f,
  };
  for (std::int32_t c = 0; c < 3; ++c) {
    for (std::int32_t x = 0; x < 16; ++x) {
      const float padding = fusedData[(static_cast<std::size_t>(c) * 16 + 0) * 16 + x];
      check(nearly(padding, expected[c], 1e-6f), "fused pad row carries the normalised pad byte");
    }
  }

  // The three channels must not collapse to one number: that is the regression
  // a single "is it 114?" check would miss.
  check(std::fabs(expected[0] - expected[1]) > 0.1f && std::fabs(expected[1] - expected[2]) > 0.1f,
        "pad normalises differently per channel");

  // Two-stage path: same plan, 8-bit output, normalised here the way the tensor
  // pass would. Both paths must write the same byte and reach the same floats.
  ImageBuffer staging = plan.apply(image.view());
  const ImageView stagingView = staging.view();
  const auto& plane = stagingView.planes[0];
  for (std::int32_t c = 0; c < 3; ++c) {
    const std::uint8_t padByte = plane.data[static_cast<std::size_t>(0) * plane.rowStride + c];
    check(padByte == 114, "the 8-bit path writes the pad byte");
  }
  for (std::int32_t x = 0; x < 16; ++x) {
    for (std::int32_t c = 0; c < 3; ++c) {
      const std::uint8_t padByte =
          plane.data[static_cast<std::size_t>(0) * plane.rowStride + static_cast<std::size_t>(x) *
                                                                         plane.pixelStride + c];
      const float value = (static_cast<float>(padByte) * 1.0f / 255.0f - planOptions.normalize.meanNormalized[c]) /
                          planOptions.normalize.stdNormalized[c];
      const float fusedValue = fusedData[(static_cast<std::size_t>(c) * 16 + 0) * 16 + x];
      check(nearly(value, fusedValue, 1e-6f), "both paths produce the same pad value");
    }
  }
}

// ---- the fused path must allocate nothing once the output buffer exists ---
void fusedPathAllocatesNothing() {
  ImageBuffer image = makePacked(37, 23, PixelFormat::RGBA8888,
                                 [](std::int32_t x, std::int32_t y, int c) {
                                   return static_cast<std::uint8_t>((x * 9 + y * 5 + c * 17) & 0xFF);
                                 });

  PreprocessOptions planOptions;
  planOptions.outputWidth = 19;
  planOptions.outputHeight = 11;
  planOptions.outputFormat = PixelFormat::RGB888;
  planOptions.interpolation = Interpolation::Bilinear;
  planOptions.normalize.scale = 1.0f / 255.0f;
  planOptions.normalize.meanNormalized = {0.485f, 0.456f, 0.406f};
  planOptions.normalize.stdNormalized = {0.229f, 0.224f, 0.225f};
  const PreprocessPlan plan = PreprocessPlan::compile(image.view(), planOptions);

  TensorBuffer destination = plan.applyToTensor(image.view());
  plan.applyToTensor(image.view(), destination);

  resetAllocationProbe();
  for (int i = 0; i < 3; ++i) {
    plan.applyToTensor(image.view(), destination);
  }
  const AllocationProbe probe = allocationProbeSnapshot();
  check(probe.imageBuffers == 0, "fused path allocates no ImageBuffer");
  check(probe.tensors == 0, "fused path allocates no TensorBuffer");
}


// ---- P2-C2: the fused YUV path must sample chroma where the oracle does -----
void fusedYuvMatchesReference() {
  struct Case {
    PixelFormat format;
    Interpolation interpolation;
    TensorLayout layout;
  };
  const Case cases[] = {
      {PixelFormat::I420, Interpolation::Bilinear, TensorLayout::NCHW},
      {PixelFormat::NV12, Interpolation::Bilinear, TensorLayout::NHWC},
      {PixelFormat::NV21, Interpolation::Nearest, TensorLayout::NCHW},
      {PixelFormat::I420, Interpolation::Nearest, TensorLayout::NHWC},
  };

  // Odd extent on purpose: the chroma plane is 17x11 for a 33x21 luma plane, so
  // a wrong ceil/floor rule shows up as a one-sample skew at the right edge.
  for (const Case& testCase : cases) {
    ImageBuffer image = makeYuv(
        33, 21, testCase.format,
        [](std::int32_t x, std::int32_t y) { return static_cast<std::uint8_t>((x * 7 + y * 3) & 0xFF); },
        [](std::int32_t x, std::int32_t y) { return static_cast<std::uint8_t>((x * 5 + y * 11 + 96) & 0xFF); },
        [](std::int32_t x, std::int32_t y) { return static_cast<std::uint8_t>((x * 13 + y * 2 + 160) & 0xFF); });

    PreprocessOptions planOptions;
    planOptions.outputWidth = 19;
    planOptions.outputHeight = 11;
    planOptions.outputFormat = PixelFormat::RGB888;
    planOptions.interpolation = testCase.interpolation;
    planOptions.layout = testCase.layout;
    planOptions.colorMatrix = YuvMatrix{ColorSpace::BT601, ColorRange::Limited};
    planOptions.normalize.scale = 1.0f / 255.0f;
    planOptions.normalize.meanNormalized = {0.485f, 0.456f, 0.406f};
    planOptions.normalize.stdNormalized = {0.229f, 0.224f, 0.225f};

    ReferenceOptions referenceOptions;
    referenceOptions.roi = {0.0f, 0.0f, 33.0f, 21.0f};
    referenceOptions.outputWidth = 19;
    referenceOptions.outputHeight = 11;
    referenceOptions.interpolation = testCase.interpolation;
    referenceOptions.layout = testCase.layout;
    referenceOptions.normalise = true;
    referenceOptions.scale = 1.0f / 255.0f;
    referenceOptions.mean = {0.485f, 0.456f, 0.406f};
    referenceOptions.stddev = {0.229f, 0.224f, 0.225f};
    // The plan's fused path is co-sited (P1 assumption); the oracle must be told
    // the same placement or the test compares two different geometries.
    referenceOptions.hasYuv = true;
    referenceOptions.yuv = {ColorSpace::BT601, ColorRange::Limited, ChromaSiting::LeftAligned};

    const PreprocessPlan plan = PreprocessPlan::compile(image.view(), planOptions);
    const TensorBuffer fused = plan.applyToTensor(image.view());
    const TensorBuffer reference = referenceToTensor(image.view(), referenceOptions);

    // B grade (§2.3): the two-stage round trip quantises to 8 bits, the fused
    // path does not, so one LSB in the pixel domain is the bound. In the
    // normalised domain that is scale/std per channel.
    const float stddev[3] = {0.229f, 0.224f, 0.225f};
    float excess = 0.0f;
    const float* luma = static_cast<const float*>(fused.data());
    const float* oracle = static_cast<const float*>(reference.data());
    const std::int32_t height = 11;
    const std::int32_t width = 19;
    const std::int32_t channels = 3;
    const bool nchw = testCase.layout == TensorLayout::NCHW;
    for (std::int32_t y = 0; y < height; ++y) {
      for (std::int32_t x = 0; x < width; ++x) {
        for (std::int32_t c = 0; c < channels; ++c) {
          const std::size_t index = nchw
                                        ? (static_cast<std::size_t>(c) * height + y) * width + x
                                        : (static_cast<std::size_t>(y) * width + x) * channels + c;
          const float tolerance = 1.0f * planOptions.normalize.scale / stddev[c];
          const float difference = std::fabs(luma[index] - oracle[index]);
          excess = std::max(excess, difference - tolerance);
        }
      }
    }
    check(excess <= 0.0f, "fused yuv matches reference");
  }
}

// ---- the YUV fused path allocates nothing either -------------------------
void fusedYuvAllocatesNothing() {
  ImageBuffer image = makeYuv(
      33, 21, PixelFormat::NV12,
      [](std::int32_t x, std::int32_t y) { return static_cast<std::uint8_t>((x * 7 + y * 3) & 0xFF); },
      [](std::int32_t x, std::int32_t y) { return static_cast<std::uint8_t>((x * 5 + y * 11 + 96) & 0xFF); },
      [](std::int32_t x, std::int32_t y) { return static_cast<std::uint8_t>((x * 13 + y * 2 + 160) & 0xFF); });

  PreprocessOptions planOptions;
  planOptions.outputWidth = 19;
  planOptions.outputHeight = 11;
  planOptions.outputFormat = PixelFormat::RGB888;
  planOptions.interpolation = Interpolation::Bilinear;
  planOptions.colorMatrix = YuvMatrix{ColorSpace::BT709, ColorRange::Limited};
  planOptions.normalize.scale = 1.0f / 255.0f;
  planOptions.normalize.meanNormalized = {0.485f, 0.456f, 0.406f};
  planOptions.normalize.stdNormalized = {0.229f, 0.224f, 0.225f};
  const PreprocessPlan plan = PreprocessPlan::compile(image.view(), planOptions);

  TensorBuffer destination = plan.applyToTensor(image.view());
  plan.applyToTensor(image.view(), destination);

  resetAllocationProbe();
  for (int i = 0; i < 3; ++i) {
    plan.applyToTensor(image.view(), destination);
  }
  const AllocationProbe probe = allocationProbeSnapshot();
  check(probe.imageBuffers == 0, "fused yuv allocates no ImageBuffer");
  check(probe.tensors == 0, "fused yuv allocates no TensorBuffer");
}


// ---- P2-C3: one compiled plan may be driven from several threads ----------
// The plan itself is immutable, but the fused kernel keeps per-thread axis
// tables and core's pool serialises external batches. Concurrent use must
// therefore produce bit-identical tensors on every thread, not merely avoid
// crashing, so this compares against a single-threaded baseline byte for byte.
void sharedPlanIsThreadSafe(const PreprocessPlan& plan, const ImageView& source,
                            const std::string& label) {
  TensorBuffer expected = plan.applyToTensor(source);
  const std::size_t bytes = expected.byteSize();
  constexpr std::int32_t kThreads = 4;
  constexpr std::int32_t kIterations = 12;

  std::atomic<std::int32_t> mismatched{0};
  std::vector<std::thread> threads;
  threads.reserve(kThreads);
  for (std::int32_t t = 0; t < kThreads; ++t) {
    threads.emplace_back([&] {
      TensorBuffer local = TensorBuffer::alloc(expected.shape(), expected.dtype());
      for (std::int32_t i = 0; i < kIterations; ++i) {
        plan.applyToTensor(source, local);
        if (std::memcmp(local.data(), expected.data(), bytes) != 0) {
          ++mismatched;
        }
      }
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
  check(mismatched.load() == 0, label + ": concurrent output matches baseline");
}

void concurrentSharedPlan() {
  ImageBuffer packed = makePacked(50, 37, PixelFormat::RGBA8888,
                                 [](std::int32_t x, std::int32_t y, int c) {
                                   return static_cast<std::uint8_t>((x * 11 + y * 3 + c * 37) & 0xFF);
                                 });
  PreprocessOptions packedOptions;
  packedOptions.resizeMode = ResizeMode::Fit;
  packedOptions.outputWidth = 160;
  packedOptions.outputHeight = 160;
  packedOptions.outputFormat = PixelFormat::RGB888;
  packedOptions.interpolation = Interpolation::Bilinear;
  packedOptions.normalize.scale = 1.0f / 255.0f;
  packedOptions.normalize.meanNormalized = {0.485f, 0.456f, 0.406f};
  packedOptions.normalize.stdNormalized = {0.229f, 0.224f, 0.225f};
  const PreprocessPlan packedPlan = PreprocessPlan::compile(packed.view(), packedOptions);
  sharedPlanIsThreadSafe(packedPlan, packed.view(), "packed plan");

  auto luma = [](std::int32_t x, std::int32_t y) {
    return static_cast<std::uint8_t>((x * 7 + y * 13) & 0xFF);
  };
  auto chromaU = [](std::int32_t x, std::int32_t y) {
    return static_cast<std::uint8_t>((x * 3 + y * 19 + 64) & 0xFF);
  };
  auto chromaV = [](std::int32_t x, std::int32_t y) {
    return static_cast<std::uint8_t>((x * 29 + y * 5 + 128) & 0xFF);
  };
  ImageBuffer yuv = makeYuv(54, 42, PixelFormat::I420, luma, chromaU, chromaV);
  PreprocessOptions yuvOptions = packedOptions;
  yuvOptions.outputWidth = 120;
  yuvOptions.outputHeight = 120;
  yuvOptions.colorMatrix = YuvMatrix{ColorSpace::BT709, ColorRange::Limited};
  const PreprocessPlan yuvPlan = PreprocessPlan::compile(yuv.view(), yuvOptions);
  sharedPlanIsThreadSafe(yuvPlan, yuv.view(), "yuv plan");
}

}  // namespace

int main() {
  solidColourIsExact();
  bgraStorageOrder();
  stepEdgePosition();
  solidYuvConversion();
  chromaSitingChangesChroma();
  oddDimensions();
  areaOfConstantIsExact();
  referenceAgreesWithPlanOnConstantImage();
  chromaOffsetConvention();
  layoutOrder();
  fusedMatchesReference();
  fusedFitPadding();
  letterboxPadValue();
  fusedPathAllocatesNothing();
  fusedYuvMatchesReference();
  fusedYuvAllocatesNothing();
  concurrentSharedPlan();

  if (failures == 0) {
    std::printf("test_reference: all checks passed\n");
    return 0;
  }
  std::fprintf(stderr, "test_reference: %d check(s) failed\n", failures);
  return 1;
}
