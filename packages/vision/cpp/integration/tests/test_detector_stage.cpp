// ------------------------------------------------------------------------------
// The Detector stage end to end: a real session over the synthetic detect graph,
// the same plan/pipeline reuse an app does, and a context map that is written
// once and read back — including through a value round trip, since a stage's
// result leaves through a format other stages have to parse.
//
// Skipped unless NITRO_ONNX_TEST_DETECT_DIR points at gen_detect_test_model.py's
// output, exactly like test_native_detect.cpp.
// ------------------------------------------------------------------------------
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <variant>
#include <vector>

#include <NitroModules/AnyMap.hpp>

#include "nitro_onnx/core/session.hpp"
#include "nitro_onnx/integration/detector_stage.hpp"
#include "nitro_onnx/integration/native_detect.hpp"
#include "nitro_onnx/models/detection.hpp"
#include "nitro_onnx/session/native_session.hpp"
#include "nitro_onnx/vision/pipeline_stage.hpp"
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

bool near(float a, float b, float tolerance = 1e-3f) { return std::fabs(a - b) <= tolerance; }

vision::ImageBuffer makeWideImage() {
  constexpr std::int32_t width = 1920;
  constexpr std::int32_t height = 1080;
  vision::ImageBuffer buffer = vision::ImageBuffer::alloc(width, height, vision::PixelFormat::RGB888);
  auto view = buffer.mutableView();
  const auto& plane = view.planes[0];
  for (std::int32_t y = 0; y < height; ++y) {
    for (std::int32_t x = 0; x < width; ++x) {
      std::uint8_t* pixel = plane.data + static_cast<std::size_t>(y) * plane.rowStride +
                            static_cast<std::size_t>(x) * plane.pixelStride;
      pixel[0] = static_cast<std::uint8_t>(x * 255 / width);
      pixel[1] = static_cast<std::uint8_t>(y * 255 / height);
      pixel[2] = 128;
    }
  }
  return buffer;
}

struct Harness {
  std::shared_ptr<vision::ImageBuffer> image;
  std::shared_ptr<vision::NativePipeline> pipeline;
  std::shared_ptr<vision::NativeImage> native;
  vision::TensorBuffer scratch;
  std::shared_ptr<core::Session> coreSession;
  std::shared_ptr<session::NativeSession> session;

  NativeDetectOptions options;

  bool build(const std::string& modelPath) {
    image = std::make_shared<vision::ImageBuffer>(makeWideImage());

    vision::PreprocessOptions preprocess;
    preprocess.outputWidth = 640;
    preprocess.outputHeight = 640;
    preprocess.resizeMode = vision::ResizeMode::Fit;
    preprocess.padValue = 114;
    preprocess.interpolation = vision::Interpolation::Bilinear;
    preprocess.layout = vision::TensorLayout::NCHW;

    const vision::PreprocessPlan plan = vision::PreprocessPlan::compile(image->view(), preprocess);
    check(plan.valid(), "plan compiles");
    pipeline = vision::nativePipeline(plan);
    check(pipeline->usable(), "pipeline is usable");
    native = vision::nativeImage(image);
    scratch = vision::TensorBuffer::alloc(pipeline->output().shape);

    coreSession = std::make_shared<core::Session>(modelPath, core::SessionOptions{});
    session = session::coreBackedSession(coreSession);
    return session != nullptr;
  }

  core::NativeResult<std::vector<models::Detection>> detect() {
    return runOnImageDetect(*pipeline, *native, scratch, *session, options);
  }
};

// Stands in for the hybrid object: it owns the session and the plan, exactly the
// split the real DetectorObject has.
class HarnessBackend final : public IDetectorBackend {
 public:
  explicit HarnessBackend(Harness& harness): harness_(harness) {}

  core::NativeResult<std::vector<models::Detection>> detect(
      const std::shared_ptr<vision::NativeImage>& image,
      const std::optional<vision::YuvMatrix>& /*frameMatrix*/,
      std::int32_t /*frameRotation*/ = 0) override {
    // A camera frame and a harness frame are different pixels, so only the
    // harness' own handle can be run here; anything else is a contract bug.
    if (image.get() != harness_.native.get()) {
      return core::NativeError{core::Error::Code::InvalidArgument, "unexpected image"};
    }
    return harness_.detect();
  }

 private:
  Harness& harness_;
};

class FailingBackend final : public IDetectorBackend {
 public:
  core::NativeResult<std::vector<models::Detection>> detect(
      const std::shared_ptr<vision::NativeImage>&,
      const std::optional<vision::YuvMatrix>& /*frameMatrix*/,
      std::int32_t /*frameRotation*/ = 0) override {
    return core::NativeError{core::Error::Code::InternalError, "backend exploded"};
  }
};

}  // namespace

int main() {
  const char* dir = std::getenv("NITRO_ONNX_TEST_DETECT_DIR");
  if (dir == nullptr || dir[0] == '\0') {
    std::printf("SKIP: set NITRO_ONNX_TEST_DETECT_DIR to gen_detect_test_model.py's output\n");
    return 0;
  }

  Harness harness;
  check(harness.build(std::string(dir) + "/yolo_raw_synthetic.onnx"), "harness builds");
  if (harness.session == nullptr) {
    std::fprintf(stderr, "FAIL: harness has no session\n");
    return 1;
  }

  // ---- the stage produces what a direct call produces ---------------------
  {
    const auto direct = harness.detect();
    const auto* directError = std::get_if<core::NativeError>(&direct);
    check(directError == nullptr, "the direct call succeeds");
    const auto& expected = std::get<std::vector<models::Detection>>(direct);
    check(!expected.empty(), "the synthetic graph yields detections");

    auto backend = std::make_shared<HarnessBackend>(harness);
    DetectorStage stage(backend);
    auto context = margelo::nitro::AnyMap::make();

    const core::NativeStatus status = stage.run(harness.native, context);
    check(std::get_if<core::NativeError>(&status) == nullptr, "the stage run succeeds");

    const auto written = readDetections(context);
    check(written.size() == expected.size(), "same count through the context");

    bool matches = written.size() == expected.size();
    for (std::size_t i = 0; matches && i < expected.size(); ++i) {
      const auto& want = expected[i];
      const auto& got = written[i];
      matches = got.classId == want.classId && near(got.score, want.score, 1e-6f) &&
                near(got.box.x0, want.box.x0) && near(got.box.y0, want.box.y0) &&
                near(got.box.x1, want.box.x1) && near(got.box.y1, want.box.y1);
      // A quad survives the round trip, since OCR reads it as the crop region.
      matches = matches && got.quad.has_value() == want.quad.has_value();
      if (matches && want.quad.has_value()) {
        for (std::size_t k = 0; k < 4; ++k) {
          matches = matches && near(got.quad->operator[](k).x, want.quad->operator[](k).x) &&
                    near(got.quad->operator[](k).y, want.quad->operator[](k).y);
        }
      }
    }
    check(matches, "boxes, scores and ids survive the value round trip");

    // The source extent travels with the boxes: a later stage cannot recover it
    // from the pipeline it does not own.
    check(context->getInt64(std::string(stage_keys::kImageWidth)) == 1920, "width written");
    check(context->getInt64(std::string(stage_keys::kImageHeight)) == 1080, "height written");
  }

  // ---- a reused context is replaced, not appended --------------------------
  {
    auto backend = std::make_shared<HarnessBackend>(harness);
    DetectorStage stage(backend);
    auto context = margelo::nitro::AnyMap::make();

    models::Detection stale;
    stale.classId = 7;
    stale.score = 0.5f;
    writeDetections(context, {stale});
    check(readDetections(context).size() == 1, "seeded context reads back");

    const core::NativeStatus status = stage.run(harness.native, context);
    check(std::get_if<core::NativeError>(&status) == nullptr, "second run succeeds");

    const auto written = readDetections(context);
    check(written.size() != 1 || written[0].classId != 7, "the stage overwrote the seeded key");

    // Running twice on the same map leaves exactly one frame's worth of boxes:
    // the array is a value, not an accumulator.
    const std::size_t once = written.size();
    stage.run(harness.native, context);
    check(readDetections(context).size() == once, "a second run does not grow the array");
  }

  // ---- failures ------------------------------------------------------------
  {
    auto backend = std::make_shared<FailingBackend>();
    DetectorStage stage(backend);
    auto context = margelo::nitro::AnyMap::make();

    const core::NativeStatus status = stage.run(harness.native, context);
    const auto* error = std::get_if<core::NativeError>(&status);
    check(error != nullptr, "a backend failure fails the stage");
    check(error != nullptr && error->code == core::Error::Code::InternalError, "the code is carried");
    check(error != nullptr && error->message == "backend exploded", "the message is carried");
    check(!context->contains(std::string(stage_keys::kDetections)), "a failed stage writes nothing");
  }

  {
    auto backend = std::make_shared<HarnessBackend>(harness);
    DetectorStage stage(backend);
    auto context = margelo::nitro::AnyMap::make();

    const core::NativeStatus noImage = stage.run(nullptr, context);
    check(std::get_if<core::NativeError>(&noImage) != nullptr, "a null frame is rejected");

    const core::NativeStatus noContext = stage.run(harness.native, nullptr);
    check(std::get_if<core::NativeError>(&noContext) != nullptr, "a null context is rejected");

    DetectorStage orphan(nullptr);
    const core::NativeStatus noBackend = orphan.run(harness.native, context);
    check(std::get_if<core::NativeError>(&noBackend) != nullptr, "a stage without a backend is rejected");
  }

  if (failures == 0) {
    std::printf("detector stage: all checks passed\n");
    return 0;
  }
  std::fprintf(stderr, "detector stage: %d failures\n", failures);
  return 1;
}
