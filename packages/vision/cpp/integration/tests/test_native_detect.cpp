// ------------------------------------------------------------------------------
// End-to-end check of the model task layer: pixels -> fused preprocess -> ONNX
// Runtime -> decode -> boxes in source pixels.
//
// Skipped unless NITRO_ONNX_TEST_DETECT_DIR points at the directory written by
// cpp/tests/gen_detect_test_model.py. Those graphs carry constant payloads, so
// what they prove is the wiring (shapes, layouts, NMS, geometry), not weights:
// real MobileNetV3 / YOLO11n exports are not in the repo.
// ------------------------------------------------------------------------------
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <variant>
#include <vector>

#include "nitro_onnx/session/native_session.hpp"
#include "nitro_onnx/core/session.hpp"
#include "nitro_onnx/integration/native_detect.hpp"
#include "nitro_onnx/integration/native_run_on_image.hpp"
#include "nitro_onnx/models/classification.hpp"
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

bool near(float a, float b, float tolerance = 1.5f) { return std::fabs(a - b) <= tolerance; }

// 1920x1080 gradient: any mistake in the source extent or the geometry shows up
// as a wrong box, and the pad bars are the same colour a YOLO plan should use.
vision::ImageBuffer makeWideImage() {
  constexpr std::int32_t width = 1920;
  constexpr std::int32_t height = 1080;
  vision::ImageBuffer buffer =
      vision::ImageBuffer::alloc(width, height, vision::PixelFormat::RGB888);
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
};

// A copy of what an app does: one plan, one session, one scratch buffer, reused.
bool makeHarness(const std::string& modelPath, Harness& out, bool letterbox,
                 std::int32_t width, std::int32_t height) {
  out.image = std::make_shared<vision::ImageBuffer>(makeWideImage());

  vision::PreprocessOptions options;
  options.outputWidth = width;
  options.outputHeight = height;
  options.resizeMode = letterbox ? vision::ResizeMode::Fit : vision::ResizeMode::Stretch;
  options.padValue = 114;
  options.interpolation = vision::Interpolation::Bilinear;
  options.layout = vision::TensorLayout::NCHW;

  const vision::PreprocessPlan plan = vision::PreprocessPlan::compile(out.image->view(), options);
  check(plan.valid(), "plan compiles");
  out.pipeline = vision::nativePipeline(plan);
  check(out.pipeline->usable(), "pipeline handle is usable");
  out.native = vision::nativeImage(out.image);
  out.scratch = vision::TensorBuffer::alloc(out.pipeline->output().shape);

  out.coreSession = std::make_shared<core::Session>(modelPath, core::SessionOptions{});
  out.session = session::coreBackedSession(out.coreSession);
  return out.session != nullptr;
}

}  // namespace

int main() {
  const char* dir = std::getenv("NITRO_ONNX_TEST_DETECT_DIR");
  if (dir == nullptr || dir[0] == '\0') {
    std::printf("SKIP: set NITRO_ONNX_TEST_DETECT_DIR to gen_detect_test_model.py's output\n");
    return 0;
  }
  const std::string root(dir);

  // ---- raw [1, 84, 8400] output, letterboxed source ------------------------
  {
    Harness harness;
    check(makeHarness(root + "/yolo_raw_synthetic.onnx", harness, true, 640, 640),
          "raw harness builds");

    // 1920x1080 into 640x640 keeps a 1/3 scale and puts 140 rows of pad on top.
    const auto& geometry = harness.pipeline->geometry();
    NativeDetectOptions options;
    options.detection.scoreThreshold = 0.25f;
    const auto result = runOnImageDetect(*harness.pipeline, *harness.native, harness.scratch,
                                         *harness.session, options);
    if (const core::NativeError* error = std::get_if<core::NativeError>(&result)) {
      std::fprintf(stderr, "FAIL: runOnImageDetect failed: %s\n", error->message.c_str());
      return 1;
    }
    const std::vector<models::Detection>& detections = std::get<std::vector<models::Detection>>(result);

    // Four boxes in the payload, one below the 0.25 threshold, all at the same
    // model-space centre so distinct classes must all survive.
    check(detections.size() == 3, "threshold keeps three of four boxes");
    if (detections.size() == 3) {
      check(detections[0].classId == 0 && near(detections[0].score, 0.9f), "best box is class 0");
      check(detections[1].classId == 7 && near(detections[1].score, 0.6f), "second is class 7");
      check(detections[2].classId == 19, "third is class 19");

      // Model box (288,288)-(352,352) -> source (864,444)-(1056,636).
      for (const auto& detection : detections) {
        check(near(detection.box.x0, 864.0f) && near(detection.box.x1, 1056.0f),
              "x maps through the 1/3 scale");
        check(near(detection.box.y0, 444.0f) && near(detection.box.y1, 636.0f),
              "y subtracts the letterbox pad");
      }
      check(detections[0].box.x1 <= 1920.0f && detections[0].box.y1 <= 1080.0f,
            "boxes stay inside the source");
    }
    check(geometry.sourceWidth() == 1920 && geometry.sourceHeight() == 1080,
          "the pipeline's geometry is the plan's");
  }

  // ---- end-to-end [1, N, 6] output ----------------------------------------
  {
    Harness harness;
    check(makeHarness(root + "/yolo_e2e_synthetic.onnx", harness, true, 640, 640),
          "end-to-end harness builds");

    NativeDetectOptions options;
    options.detection.endToEnd = true;
    options.detection.scoreThreshold = 0.25f;
    const auto result = runOnImageDetect(*harness.pipeline, *harness.native, harness.scratch,
                                         *harness.session, options);
    if (const core::NativeError* error = std::get_if<core::NativeError>(&result)) {
      std::fprintf(stderr, "FAIL: end-to-end detect failed: %s\n", error->message.c_str());
      return 1;
    }
    const std::vector<models::Detection>& detections = std::get<std::vector<models::Detection>>(result);
    check(detections.size() == 3, "three rows pass the threshold");
    if (detections.size() == 3) {
      // Two overlapping rows of the same class must both survive: the graph's
      // rows are final and a second pass would silently delete one.
      int classThree = 0;
      for (const auto& detection : detections) {
        classThree += detection.classId == 3 ? 1 : 0;
      }
      check(classThree == 2, "an end-to-end output is not suppressed again");
      check(near(detections[0].score, 0.95f), "rows are ordered by score");
      // Row 1: (100,140)-(180,220) in model space -> (300,0)-(540,240) in source.
      check(near(detections[0].box.x0, 300.0f) && near(detections[0].box.y0, 0.0f),
            "the e2e corner maps back to the source");
    }
  }

  // ---- outputName resolves against the requested order, not metadata ------
  {
    Harness harness;
    check(makeHarness(root + "/yolo_two_output_synthetic.onnx", harness, true, 640, 640),
          "two-output harness builds");
    check(harness.session->outputs().size() == 2, "the model declares two outputs");
    check(harness.session->outputs()[0].name == "output0", "output0 is declared first");

    // Request the pair in reverse order and decode the one declared first.
    // Matching against metadata order would pick outputs[0], i.e. "aux".
    NativeDetectOptions reversed;
    reversed.run.outputNames = {"aux", "output0"};
    reversed.outputName = "output0";
    reversed.detection.endToEnd = true;
    reversed.detection.scoreThreshold = 0.2f;
    const auto reversedResult = runOnImageDetect(*harness.pipeline, *harness.native,
                                                 harness.scratch, *harness.session, reversed);
    if (const core::NativeError* error = std::get_if<core::NativeError>(&reversedResult)) {
      std::fprintf(stderr, "FAIL: reversed-order decode failed: %s\n", error->message.c_str());
      return 1;
    }
    const std::vector<models::Detection>& reversedDetections =
        std::get<std::vector<models::Detection>>(reversedResult);
    check(reversedDetections.size() == 1, "the reversed request decodes one box");
    if (reversedDetections.size() == 1) {
      // output0's row is (10,200)-(50,240) in model space, i.e. (30,180)-(150,300)
      // after the 1/3 letterbox; aux's row starts at (180,480).
      check(near(reversedDetections.front().box.x0, 30.0f) &&
                near(reversedDetections.front().box.y0, 180.0f) &&
                reversedDetections.front().classId == 1,
            "the requested name decides which tensor is decoded");
    }

    // Request only the second declared output: its metadata index is 1, which
    // is out of range in a one-element result, so this is the case that used to
    // fail with InternalError.
    NativeDetectOptions single;
    single.run.outputNames = {"aux"};
    single.outputName = "aux";
    single.detection.endToEnd = true;
    single.detection.scoreThreshold = 0.2f;
    const auto singleResult = runOnImageDetect(*harness.pipeline, *harness.native,
                                               harness.scratch, *harness.session, single);
    if (const core::NativeError* error = std::get_if<core::NativeError>(&singleResult)) {
      std::fprintf(stderr, "FAIL: single non-first output decode failed: %s\n",
                   error->message.c_str());
      return 1;
    }
    const std::vector<models::Detection>& singleDetections =
        std::get<std::vector<models::Detection>>(singleResult);
    check(singleDetections.size() == 1, "the single request decodes one box");
    if (singleDetections.size() == 1) {
      check(near(singleDetections.front().box.x0, 180.0f) &&
                near(singleDetections.front().box.y0, 480.0f) &&
                singleDetections.front().classId == 2,
            "the second declared output decodes as itself");
    }

    // Asking to decode an output that was not requested is a caller error.
    NativeDetectOptions mismatch;
    mismatch.run.outputNames = {"aux"};
    mismatch.outputName = "output0";
    const auto mismatchResult = runOnImageDetect(*harness.pipeline, *harness.native,
                                                 harness.scratch, *harness.session, mismatch);
    const core::NativeError* mismatchError = std::get_if<core::NativeError>(&mismatchResult);
    check(mismatchError != nullptr &&
              mismatchError->code == core::Error::Code::InvalidArgument,
          "decoding an unrequested output is InvalidArgument");
  }

  // ---- classification over the same chain ---------------------------------
  {
    Harness harness;
    check(makeHarness(root + "/classifier_synthetic.onnx", harness, false, 224, 224),
          "classifier harness builds");

    const auto result =
        runOnImage(*harness.pipeline, *harness.native, harness.scratch, *harness.session, {});
    if (const core::NativeError* error = std::get_if<core::NativeError>(&result)) {
      std::fprintf(stderr, "FAIL: classifier run failed: %s\n", error->message.c_str());
      return 1;
    }
    const std::vector<core::Tensor>& outputs = std::get<std::vector<core::Tensor>>(result);
    check(outputs.size() == 1, "the classifier emits one tensor");

    core::TensorView view;
    view.data = outputs.front().data();
    view.bytes = outputs.front().byteSize();
    view.shape = outputs.front().shape();
    view.dtype = outputs.front().dtype();

    std::vector<std::string> labels;
    for (int i = 0; i < 10; ++i) {
      labels.push_back("class" + std::to_string(i));
    }
    const models::Classification best = models::classifyTop(view, labels);
    // The payload's largest logit is 3.0 at index 6.
    check(best.index == 6, "argmax lands on the largest logit");
    check(best.score < 1.0f, "softmax keeps the score below one");
    check(best.score > 0.4f && best.score < 0.9f, "the softmax probability is plausible");

    const auto top3 = models::classify(view, labels, models::ClassifyOptions{true, 3});
    check(top3.size() == 3 && top3[0].index == 6 && top3[1].index == 1,
          "top-k ranks by logit");
  }

  if (failures == 0) {
    std::printf("OK: native detect checks passed\n");
  }
  return failures == 0 ? 0 : 1;
}
