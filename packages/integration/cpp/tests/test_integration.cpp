// ------------------------------------------------------------------------------
// Checks the image-to-model-input contract.
//
// The only untested part of the integration layer is the session call itself:
// everything before it is here, because a mismatch between what a plan produces
// and what a model declares is the mistake this layer exists to catch, and it
// does not need a runtime binary to reproduce.
// ------------------------------------------------------------------------------
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "nitro_onnx/core/error.hpp"
#include "nitro_onnx/core/metadata.hpp"
#include "nitro_onnx/integration/image_input.hpp"
#include "nitro_onnx/integration/run_on_image.hpp"
#include "nitro_onnx/vision/error.hpp"
#include "nitro_onnx/vision/vision.hpp"

using namespace nitro_onnx::integration;
using namespace nitro_onnx;

namespace {

int failures = 0;

void check(bool condition, const std::string& label) {
  if (!condition) {
    ++failures;
    std::fprintf(stderr, "FAIL: %s\n", label.c_str());
  }
}

core::TensorInfo modelInput(std::vector<std::int64_t> shape, core::DType dtype,
                            const std::string& name = "images") {
  core::TensorInfo info;
  info.name = name;
  info.dtype = dtype;
  info.shape = std::move(shape);
  return info;
}

vision::ImageBuffer makeImage(std::int32_t width, std::int32_t height) {
  vision::ImageBuffer buffer = vision::ImageBuffer::alloc(width, height, vision::PixelFormat::RGB888);
  auto view = buffer.mutableView();
  const auto& plane = view.planes[0];
  for (std::int32_t y = 0; y < height; ++y) {
    for (std::int32_t x = 0; x < width; ++x) {
      std::uint8_t* pixel = plane.data + static_cast<std::size_t>(y) * plane.rowStride +
                            static_cast<std::size_t>(x) * plane.pixelStride;
      pixel[0] = static_cast<std::uint8_t>(x * 4);
      pixel[1] = static_cast<std::uint8_t>(y * 4);
      pixel[2] = 64;
    }
  }
  return buffer;
}

vision::PreprocessOptions optionsFor(std::int32_t size) {
  vision::PreprocessOptions options;
  options.outputWidth = size;
  options.outputHeight = size;
  options.outputFormat = vision::PixelFormat::RGB888;
  options.layout = vision::TensorLayout::NCHW;
  options.interpolation = vision::Interpolation::Bilinear;
  options.normalize.meanNormalized = {0.0f, 0.0f, 0.0f};
  options.normalize.stdNormalized = {1.0f, 1.0f, 1.0f};
  options.normalize.scale = 1.0f / 255.0f;
  return options;
}

void exactShapeIsAccepted() {
  const auto info = modelInput({1, 3, 224, 224}, core::DType::Float32);
  const InputCheck result = checkImageInput({1, 3, 224, 224}, core::DType::Float32, info);
  check(result.ok(), "matching shape and dtype are accepted");
  check(describe(result, {1, 3, 224, 224}, core::DType::Float32, info).find("images") !=
            std::string::npos,
        "describe names the input");
}

void dynamicDimensionsAreAccepted() {
  const auto info = modelInput({-1, 3, -1, -1}, core::DType::Float32);
  check(checkImageInput({1, 3, 640, 640}, core::DType::Float32, info).ok(),
        "every dynamic dimension accepts the produced size");
  check(checkImageInput({1, 3, 224, 224}, core::DType::Float32, info).ok(),
        "dynamic extent accepts a different size");
}

void fixedDimensionsMustAgree() {
  const auto info = modelInput({1, 3, 640, 640}, core::DType::Float32);
  const InputCheck result = checkImageInput({1, 3, 224, 224}, core::DType::Float32, info);
  check(result.issue == InputIssue::Dimension, "a fixed dimension that differs is rejected");
  check(result.dimension == 2, "the failing axis is reported");
  check(result.expected == 640 && result.actual == 224, "both sizes are reported");

  const std::string message = describe(result, {1, 3, 224, 224}, core::DType::Float32, info);
  check(message.find("axis 2") != std::string::npos, "message names the axis");
  check(message.find("640") != std::string::npos && message.find("224") != std::string::npos,
        "message states both sizes");
}

void dtypeAndRankAreRejected() {
  const auto float16 = modelInput({1, 3, 224, 224}, core::DType::Float16);
  check(checkImageInput({1, 3, 224, 224}, core::DType::Float32, float16).issue ==
            InputIssue::DType,
        "a model that wants float16 rejects the float32 plan");

  // Same rank, same three sizes, different order: the sizes are fine and the
  // axes are not, which is what the message has to say.
  const auto nhwc = modelInput({1, 224, 224, 3}, core::DType::Float32);
  const InputCheck layout = checkImageInput({1, 3, 224, 224}, core::DType::Float32, nhwc);
  check(layout.issue == InputIssue::Layout, "NCHW against NHWC is reported as a layout problem");
  check(describe(layout, {1, 3, 224, 224}, core::DType::Float32, nhwc).find("permutation") !=
            std::string::npos,
        "message says the shapes are permutations");

  const auto rankInfo = modelInput({1, 3, 224}, core::DType::Float32);
  const InputCheck rank = checkImageInput({1, 3, 224, 224}, core::DType::Float32, rankInfo);
  check(rank.issue == InputIssue::Rank && rank.expected == 3 && rank.actual == 4,
        "a rank that differs is reported with both ranks");
}

void batchLargerThanOneIsRejected() {
  const auto info = modelInput({4, 3, 224, 224}, core::DType::Float32);
  const InputCheck result = checkImageInput({1, 3, 224, 224}, core::DType::Float32, info);
  check(result.issue == InputIssue::BatchTooSmall, "a fixed batch of 4 cannot be filled by one image");
  check(describe(result, {1, 3, 224, 224}, core::DType::Float32, info).find("batch") !=
            std::string::npos,
        "message says it is a batch problem");
}

void nonTensorInputsAreRejected() {
  core::TensorInfo info;
  info.name = "tokens";
  info.isTensor = false;
  info.typeName = "sequence";
  check(checkImageInput({1, 3, 224, 224}, core::DType::Float32, info).issue ==
            InputIssue::NotATensor,
        "a sequence input cannot take tensor data");
}

void stageImageProducesThePlanLayout() {
  const vision::ImageBuffer image = makeImage(64, 64);
  const vision::PreprocessPlan plan =
      vision::PreprocessPlan::compile(image.view(), optionsFor(32));
  const auto info = modelInput({1, 3, 32, 32}, core::DType::Float32);

  vision::TensorBuffer dst = vision::TensorBuffer::alloc(plan.output().shape, plan.output().dtype);
  stageImage(plan, image.view(), dst, info);

  check(dst.shape() == std::vector<std::int64_t>({1, 3, 32, 32}), "dst is NCHW 1x3x32x32");
  check(dst.byteSize() == 3 * 32 * 32 * sizeof(float), "dst byte size is dense float32");
  check(dst.dtype() == core::DType::Float32, "dst keeps the plan's dtype");

  // The buffer has to carry real values, not a zero-initialised shell: the
  // first channel of a gradient image cannot be all zeros everywhere.
  const float* values = static_cast<const float*>(dst.data());
  float min = values[0];
  float max = values[0];
  for (std::size_t i = 0; i < 32 * 32; ++i) {
    min = std::fmin(min, values[i]);
    max = std::fmax(max, values[i]);
  }
  check(max > min, "the staged tensor holds the image's gradient");
}

void stageImageReusesTheCallerBuffer() {
  const vision::ImageBuffer image = makeImage(64, 64);
  const vision::PreprocessPlan plan =
      vision::PreprocessPlan::compile(image.view(), optionsFor(32));
  const auto info = modelInput({-1, 3, -1, -1}, core::DType::Float32);

  vision::TensorBuffer dst = vision::TensorBuffer::alloc(plan.output().shape, plan.output().dtype);
  const void* first = dst.data();
  stageImage(plan, image.view(), dst, info);
  stageImage(plan, image.view(), dst, info);
  check(dst.data() == first, "a reused buffer is written in place, not reallocated");
}

void stageImageRejectsAMismatchedModel() {
  const vision::ImageBuffer image = makeImage(64, 64);
  const vision::PreprocessPlan plan =
      vision::PreprocessPlan::compile(image.view(), optionsFor(32));
  const auto info = modelInput({1, 3, 224, 224}, core::DType::Float32);

  vision::TensorBuffer dst = vision::TensorBuffer::alloc(plan.output().shape, plan.output().dtype);
  bool threw = false;
  try {
    stageImage(plan, image.view(), dst, info);
  } catch (const core::Error& error) {
    threw = error.code() == core::Error::Code::InvalidArgument && std::string(error.what()).find(
                                                                        "axis 2") != std::string::npos;
  }
  check(threw, "a plan that does not match the model throws InvalidArgument naming the axis");
}

void stageImageChecksTheModelBeforePixels() {
  const vision::ImageBuffer image = makeImage(64, 64);
  const vision::PreprocessPlan plan =
      vision::PreprocessPlan::compile(image.view(), optionsFor(32));
  const auto info = modelInput({1, 3, 224, 224}, core::DType::Float32);

  vision::TensorBuffer dst = vision::TensorBuffer::alloc(plan.output().shape, plan.output().dtype);
  std::memset(dst.mutableData(), 0x7f, dst.byteSize());
  bool threw = false;
  try {
    stageImage(plan, image.view(), dst, info);
  } catch (const core::Error&) {
    threw = true;
  }
  check(threw, "a mismatched model still throws");

  // The same order the JS and native runOnImage paths use: a shape the model
  // cannot accept must not buy a full preprocess pass first.
  const unsigned char* bytes = static_cast<const unsigned char*>(dst.data());
  bool untouched = true;
  for (std::size_t i = 0; i < dst.byteSize(); ++i) {
    untouched = untouched && bytes[i] == 0x7f;
  }
  check(untouched, "a rejected model leaves the destination untouched");
}

void stageImageAllocatingOverloadRejectsAMismatchedModel() {
  const vision::ImageBuffer image = makeImage(64, 64);
  const vision::PreprocessPlan plan =
      vision::PreprocessPlan::compile(image.view(), optionsFor(32));
  const auto info = modelInput({1, 3, 224, 224}, core::DType::Float32);

  bool threw = false;
  try {
    // The overload that allocates its own buffer has to reach the same verdict
    // as the caller-supplied one: it is checked before the allocation, not after.
    (void)stageImage(plan, image.view(), info);
  } catch (const core::Error& error) {
    threw = error.code() == core::Error::Code::InvalidArgument &&
            std::string(error.what()).find("axis 2") != std::string::npos;
  }
  check(threw, "the allocating overload rejects a mismatched model with the same message");
}

void stageImageRejectsAnUncompiledPlan() {
  const vision::PreprocessPlan plan;
  const vision::ImageBuffer image = makeImage(8, 8);
  const auto info = modelInput({1, 3, 8, 8}, core::DType::Float32);
  vision::TensorBuffer dst = vision::TensorBuffer::alloc({1, 3, 8, 8}, core::DType::Float32);
  bool threw = false;
  try {
    stageImage(plan, image.view(), dst, info);
  } catch (const vision::Error& error) {
    threw = error.code() == vision::Error::Code::InvalidArgument;
  }
  check(threw, "an empty plan is rejected before it touches pixels");
}

}  // namespace

int main() {
  exactShapeIsAccepted();
  dynamicDimensionsAreAccepted();
  fixedDimensionsMustAgree();
  dtypeAndRankAreRejected();
  batchLargerThanOneIsRejected();
  nonTensorInputsAreRejected();
  stageImageProducesThePlanLayout();
  stageImageReusesTheCallerBuffer();
  stageImageRejectsAMismatchedModel();
  stageImageChecksTheModelBeforePixels();
  stageImageAllocatingOverloadRejectsAMismatchedModel();
  stageImageRejectsAnUncompiledPlan();

  if (failures == 0) {
    std::printf("OK: integration input contract checks passed\n");
    return 0;
  }
  std::printf("%d check(s) failed\n", failures);
  return 1;
}
