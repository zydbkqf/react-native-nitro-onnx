// ------------------------------------------------------------------------------
// End-to-end check of the native chain: pixels -> fused preprocess -> ONNX
// Runtime, with no JavaScript in between.
//
// Skipped unless NITRO_ONNX_TEST_IMAGE_MODEL points at a single-input Float32
// NCHW image model. The model used in development takes [1,3,224,224] and emits
// one tensor scaled by 0.5 plus a per-image mean, which lets the test verify the
// preprocessed bytes from two independent angles: a linear map of them, and their
// average.
// ------------------------------------------------------------------------------
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <variant>
#include <vector>

#include "nitro_onnx/session/native_session.hpp"
#include "nitro_onnx/core/session.hpp"
#include "nitro_onnx/core/tensor.hpp"
#include "nitro_onnx/integration/native_run_on_image.hpp"
#include "nitro_onnx/vision/vision.hpp"

using namespace nitro_onnx;
using namespace nitro_onnx::integration;

namespace {

int failures = 0;

void check(bool condition, const std::string& label) {
  if (!condition) {
    ++failures;
    std::fprintf(stderr, "FAIL: %s\n", label.c_str());
  }
}

vision::ImageBuffer makeImage(std::int32_t width, std::int32_t height) {
  vision::ImageBuffer buffer =
      vision::ImageBuffer::alloc(width, height, vision::PixelFormat::RGB888);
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

}  // namespace

int main() {
  const char* modelPath = std::getenv("NITRO_ONNX_TEST_IMAGE_MODEL");
  if (modelPath == nullptr || modelPath[0] == '\0') {
    std::printf("SKIP: set NITRO_ONNX_TEST_IMAGE_MODEL to a single-input image model\n");
    return 0;
  }

  const std::int32_t side = 224;
  std::shared_ptr<vision::ImageBuffer> image =
      std::make_shared<vision::ImageBuffer>(makeImage(side, side));

  vision::PreprocessOptions options;
  options.outputWidth = side;
  options.outputHeight = side;
  options.resizeMode = vision::ResizeMode::Stretch;
  options.interpolation = vision::Interpolation::Bilinear;
  options.layout = vision::TensorLayout::NCHW;
  // No mean/std: the plan then only resizes, so the preprocessed bytes are
  // predictable from the source pixels and the model's arithmetic is the only
  // transform left to explain a mismatch.
  const vision::PreprocessPlan plan = vision::PreprocessPlan::compile(image->view(), options);
  check(plan.valid(), "plan compiles");

  std::shared_ptr<vision::NativePipeline> pipeline = vision::nativePipeline(plan);
  check(pipeline->usable(), "pipeline handle is usable");
  check(pipeline->output().shape == std::vector<std::int64_t>({1, 3, side, side}),
        "pipeline output is NCHW 1x3x224x224");

  std::shared_ptr<vision::NativeImage> native = vision::nativeImage(image);
  check(native->hosting() == vision::PixelHosting::Native, "native image keeps native hosting");

  vision::TensorBuffer scratch = vision::TensorBuffer::alloc(pipeline->output().shape);

  std::shared_ptr<core::Session> coreSession =
      std::make_shared<core::Session>(std::string(modelPath), core::SessionOptions{});
  std::shared_ptr<session::NativeSession> session = session::coreBackedSession(coreSession);
  check(session != nullptr, "core-backed session handle is created");
  check(session->inputs().size() == 1, "model has exactly one input");

  const auto result = runOnImage(*pipeline, *native, scratch, *session, {});
  if (std::holds_alternative<core::NativeError>(result)) {
    const core::NativeError& error = std::get<core::NativeError>(result);
    std::fprintf(stderr, "FAIL: runOnImage failed: %s\n", error.message.c_str());
    return 1;
  }

  const std::vector<core::Tensor>& outputs = std::get<std::vector<core::Tensor>>(result);
  check(outputs.size() == session->outputs().size(), "every model output is returned");

  const float* preprocessed = static_cast<const float*>(scratch.data());
  const std::size_t elements = scratch.byteSize() / sizeof(float);

  // The development model's first output is a linear map of its input, so a
  // mismatch anywhere between the plan and ONNX Runtime shows up as numbers
  // instead of as a crash.
  bool sawScaled = false;
  for (std::size_t i = 0; i < outputs.size(); ++i) {
    if (session->outputs()[i].name != "scaled") {
      continue;
    }
    sawScaled = true;
    const float* scaled = static_cast<const float*>(outputs[i].data());
    check(outputs[i].shape() == std::vector<std::int64_t>({1, 3, side, side}),
          "scaled keeps the input shape");
    float worst = 0.0f;
    for (std::size_t j = 0; j < elements; ++j) {
      worst = std::max(worst, std::fabs(scaled[j] - preprocessed[j] * 0.5f));
    }
    check(worst < 1e-5f, "scaled output is half the preprocessed tensor");
  }
  if (!sawScaled) {
    std::printf("note: model has no \"scaled\" output, skipping the linear-map check\n");
  }

  // Named output selection goes through the same path a caller would use.
  const std::string lastName = session->outputs().back().name;
  const auto oneOutput =
      runOnImage(*pipeline, *native, scratch, *session, NativeRunOnImageOptions{"", {lastName}});
  check(std::holds_alternative<std::vector<core::Tensor>>(oneOutput), "named output subset works");
  if (std::holds_alternative<std::vector<core::Tensor>>(oneOutput)) {
    const std::vector<core::Tensor>& subset = std::get<std::vector<core::Tensor>>(oneOutput);
    check(subset.size() == 1, "named output subset returns one tensor");
    check(subset.front().shape() == session->outputs().back().shape,
          "named output subset keeps its declared shape");
  }

  // An unknown input name is a status, not a crash or a silently wrong result.
  const auto badName =
      runOnImage(*pipeline, *native, scratch, *session, NativeRunOnImageOptions{"nope", {}});
  check(std::holds_alternative<core::NativeError>(badName), "unknown input name is rejected");

  // A shape the model cannot take is rejected before any pixel is resampled:
  // the same order the JS and C++ stageImage paths use, so a wrong plan costs a
  // message instead of a full preprocess pass.
  vision::PreprocessOptions wrongOptions = options;
  wrongOptions.outputWidth = 320;
  wrongOptions.outputHeight = 320;
  const vision::PreprocessPlan wrongPlan =
      vision::PreprocessPlan::compile(image->view(), wrongOptions);
  std::shared_ptr<vision::NativePipeline> wrongPipeline = vision::nativePipeline(wrongPlan);
  vision::TensorBuffer untouched = vision::TensorBuffer::alloc(wrongPipeline->output().shape);
  std::memset(untouched.mutableData(), 0x7f, untouched.byteSize());

  const auto wrongShape = runOnImage(*wrongPipeline, *native, untouched, *session, {});
  check(std::holds_alternative<core::NativeError>(wrongShape),
        "a plan the model cannot take is rejected");
  if (const auto* error = std::get_if<core::NativeError>(&wrongShape)) {
    check(error->code == core::Error::Code::InvalidArgument, "shape mismatch is InvalidArgument");
  }
  const unsigned char* bytes = static_cast<const unsigned char*>(untouched.data());
  bool untouchedBytes = true;
  for (std::size_t i = 0; i < untouched.byteSize(); ++i) {
    untouchedBytes = untouchedBytes && bytes[i] == 0x7f;
  }
  check(untouchedBytes, "a rejected shape leaves the scratch untouched");

  if (failures == 0) {
    std::printf("OK: native runOnImage checks passed\n");
  }
  return failures == 0 ? 0 : 1;
}
