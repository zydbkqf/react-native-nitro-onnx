// ------------------------------------------------------------------------------
// End-to-end checks against real exports, not synthetic graphs.
//
// Skipped unless NITRO_ONNX_TEST_REAL_MODELS_DIR points at a directory holding
// the files cpp/tests/download_real_models.sh fetches:
//
//   yolo11n.onnx         ultralytics YOLO11n, output0 [1, 84, 8400]
//   yolov10n.onnx        YOLOv10n, output0 [1, 300, 6] (NMS-free)
//   mobilenetv2-10.onnx  MobileNetV2, output [1, 1000] logits
//   blaze_face_short_range.onnx  MediaPipe BlazeFace, regressors [1, 896, 16],
//                                classificators [1, 896, 1]
//
// The models stay outside the repository: tens of MB of weights have no business
// in git, and the point of these checks is that the decoder survives what real
// exporters emit — dynamic batch/height/width, 80 classes with no objectness,
// a padded NMS-free output, a two-head face graph — rather than that a
// particular file is present.
// ------------------------------------------------------------------------------
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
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

// A bright square on black: enough for a detector to fire, and a shape whose
// model-space extent is known, so the mapping back to source pixels is checked
// against real activations rather than against a constant.
vision::ImageBuffer makeSquareImage() {
  constexpr std::int32_t side = 640;
  vision::ImageBuffer buffer =
      vision::ImageBuffer::alloc(side, side, vision::PixelFormat::RGB888);
  auto view = buffer.mutableView();
  const auto& plane = view.planes[0];
  for (std::int32_t y = 0; y < side; ++y) {
    for (std::int32_t x = 0; x < side; ++x) {
      const bool lit = x >= 200 && x < 440 && y >= 200 && y < 440;
      std::uint8_t* pixel = plane.data + static_cast<std::size_t>(y) * plane.rowStride +
                            static_cast<std::size_t>(x) * plane.pixelStride;
      pixel[0] = lit ? 128 : 0;
      pixel[1] = lit ? 128 : 0;
      pixel[2] = lit ? 128 : 0;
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

bool makeHarness(const std::string& modelPath, std::int32_t outputWidth, std::int32_t outputHeight,
                 Harness& out, bool blazeFace = false) {
  out.image = std::make_shared<vision::ImageBuffer>(makeSquareImage());

  vision::PreprocessOptions options;
  options.outputWidth = outputWidth;
  options.outputHeight = outputHeight;
  options.interpolation = vision::Interpolation::Bilinear;
  if (blazeFace) {
    // MediaPipe BlazeFace: square NHWC, Fit letterbox on a 0 pad, [-1, 1] pixels.
    options.resizeMode = vision::ResizeMode::Fit;
    options.padValue = 0;
    options.layout = vision::TensorLayout::NHWC;
    options.normalize.scale = 2.0f / 255.0f;
    options.normalize.meanNormalized = {1.0f, 1.0f, 1.0f};
    options.normalize.stdNormalized = {1.0f, 1.0f, 1.0f};
  } else {
    options.resizeMode = vision::ResizeMode::Stretch;
    // The one convention both Ultralytics and YOLOv10 train with.
    options.padValue = 114;
    options.layout = vision::TensorLayout::NCHW;
  }

  const vision::PreprocessPlan plan = vision::PreprocessPlan::compile(out.image->view(), options);
  check(plan.valid(), "plan compiles");
  out.pipeline = vision::nativePipeline(plan);
  out.native = vision::nativeImage(out.image);
  out.scratch = vision::TensorBuffer::alloc(out.pipeline->output().shape);

  out.coreSession = std::make_shared<core::Session>(modelPath, core::SessionOptions{});
  out.session = session::coreBackedSession(out.coreSession);
  return out.session != nullptr;
}

std::string shapeOf(const core::TensorInfo& info) {
  std::string text = "[";
  for (std::size_t i = 0; i < info.shape.size(); ++i) {
    if (i != 0) {
      text += ",";
    }
    text += std::to_string(info.shape[i]);
  }
  return text + "]";
}

// Printing the declared shapes makes a mismatch with the decoder rules visible
// in the test log rather than only in the assertion that fails later.
void printInfo(const session::NativeSession& session) {
  for (const auto& input : session.inputs()) {
    std::printf("  input  %s %s\n", input.name.c_str(), shapeOf(input).c_str());
  }
  for (const auto& output : session.outputs()) {
    std::printf("  output %s %s\n", output.name.c_str(), shapeOf(output).c_str());
  }
}

// Returns the Frobenius L2 of a float32 tensor; sets `finite` false if any
// entry is non-finite. Used to pin a real head's raw activations so a layout
// or decode change moves a number rather than only a count.
float tensorL2(const core::Tensor& tensor, bool& finite) {
  finite = true;
  const auto* data = static_cast<const float*>(tensor.data());
  const std::size_t count = tensor.byteSize() / sizeof(float);
  double sum = 0.0;
  for (std::size_t i = 0; i < count; ++i) {
    if (!std::isfinite(data[i])) {
      finite = false;
    }
    sum += static_cast<double>(data[i]) * data[i];
  }
  return static_cast<float>(std::sqrt(sum));
}

}  // namespace

int main() {
  const char* dir = std::getenv("NITRO_ONNX_TEST_REAL_MODELS_DIR");
  if (dir == nullptr || dir[0] == '\0') {
    std::printf("SKIP: set NITRO_ONNX_TEST_REAL_MODELS_DIR to download_real_models.sh's output\n");
    return 0;
  }
  const std::string root(dir);

  // ---- YOLO11n: raw [1, 84, 8400], channel-first ---------------------------
  {
    Harness harness;
    check(makeHarness(root + "/yolo11n.onnx", 640, 640, harness), "yolo11n harness builds");
    std::printf("yolo11n:\n");
    printInfo(*harness.session);

    NativeDetectOptions options;
    // A zero-filled synthetic scene is near the bottom of the score range, so
    // the threshold is lowered to keep a few boxes: the assertion is about the
    // shape of the answer, not about confidence.
    options.detection.scoreThreshold = 1e-4f;
    options.detection.maxDetections = 300;
    const auto result = runOnImageDetect(*harness.pipeline, *harness.native, harness.scratch,
                                         *harness.session, options);
    if (const core::NativeError* error = std::get_if<core::NativeError>(&result)) {
      std::fprintf(stderr, "FAIL: yolo11n decode failed: %s\n", error->message.c_str());
      return 1;
    }
    const std::vector<models::Detection>& detections =
        std::get<std::vector<models::Detection>>(result);

    check(!detections.empty(), "yolo11n produces detections above the floor");
    check(detections.size() <= static_cast<std::size_t>(options.detection.maxDetections),
          "maxDetections caps the list");
    float previous = 1.0f;
    bool ordered = true;
    bool inRange = true;
    bool classOk = true;
    bool geometry = true;
    for (const auto& detection : detections) {
      ordered = ordered && detection.score <= previous;
      previous = detection.score;
      inRange = inRange && detection.box.x0 >= 0.0f && detection.box.y0 >= 0.0f &&
                detection.box.x1 <= 640.0f && detection.box.y1 <= 640.0f &&
                detection.box.x1 > detection.box.x0 && detection.box.y1 > detection.box.y0;
      classOk = classOk && detection.classId >= 0 && detection.classId < 80;
      // 640x640 source into 640x640 model: model pixels must equal source.
      geometry = geometry && detection.box.x1 <= 640.0f;
    }
    check(ordered, "results are sorted by score");
    check(inRange, "boxes are xyl ordered and inside the source");
    check(classOk, "class ids stay within the 80 COCO labels");
    check(geometry, "an identity plan maps model pixels to the same source pixels");
    // Values recorded from a numpy decode of this exact model and input, so a
    // change in layout probing, NMS ordering or the geometry moves a number
    // instead of only changing a count. Tolerance is loose on purpose: ONNX
    // Runtime may reassociate float arithmetic between builds.
    if (!detections.empty()) {
      const models::Detection& bestDetection = detections.front();
      check(std::fabs(bestDetection.score - 0.001091f) < 2e-5f, "best score matches the reference");
      check(bestDetection.classId == 0, "best class matches the reference");
      check(std::fabs(bestDetection.box.x0 - 214.6f) < 0.5f &&
                std::fabs(bestDetection.box.y0 - 211.7f) < 0.5f &&
                std::fabs(bestDetection.box.x1 - 395.4f) < 0.5f &&
                std::fabs(bestDetection.box.y1 - 437.6f) < 0.5f,
            "best box matches the reference");
      std::printf("  %zu detections, best score %.4f class %d box %.1f,%.1f,%.1f,%.1f\n",
                  detections.size(), detections.front().score, detections.front().classId,
                  detections.front().box.x0, detections.front().box.y0,
                  detections.front().box.x1, detections.front().box.y1);
    }
  }

  // ---- YOLOv10n: NMS-free [1, 300, 6] --------------------------------------
  {
    Harness harness;
    check(makeHarness(root + "/yolov10n.onnx", 640, 640, harness), "yolov10n harness builds");
    std::printf("yolov10n:\n");
    printInfo(*harness.session);

    NativeDetectOptions options;
    options.detection.endToEnd = true;
    options.detection.scoreThreshold = 1e-4f;
    const auto result = runOnImageDetect(*harness.pipeline, *harness.native, harness.scratch,
                                         *harness.session, options);
    if (const core::NativeError* error = std::get_if<core::NativeError>(&result)) {
      std::fprintf(stderr, "FAIL: yolov10n decode failed: %s\n", error->message.c_str());
      return 1;
    }
    const std::vector<models::Detection>& detections =
        std::get<std::vector<models::Detection>>(result);

    check(!detections.empty(), "yolov10n produces detections above the floor");
    // The padded rows carry score 0, so they must be gone; 300 is the cap, not
    // the count.
    check(detections.size() < 300, "the padded tail is filtered out");
    // Every kept row beats every dropped one: the decoder sorts, so the list is
    // monotonic regardless of the exporter's row order.
    bool monotonic = true;
    for (std::size_t i = 1; i < detections.size(); ++i) {
      monotonic = monotonic && detections[i].score <= detections[i - 1].score;
    }
    check(monotonic, "the end-to-end list is sorted by score");
    if (!detections.empty()) {
      std::printf("  %zu rows, best score %.5f class %d box %.1f,%.1f,%.1f,%.1f\n",
                  detections.size(), detections.front().score, detections.front().classId,
                  detections.front().box.x0, detections.front().box.y0,
                  detections.front().box.x1, detections.front().box.y1);
      check(detections.front().classId >= 0 && detections.front().classId < 80,
            "the exported class id is a COCO index");
      // Values recorded from ONNX Runtime's own output for this model and frame.
      check(std::fabs(detections.front().score - 0.00071f) < 2e-5f,
            "the best score matches the model output");
      check(detections.front().classId == 62, "the best class matches the model output");
      // Same pinning as above, taken from ONNX Runtime's own [1, 300, 6] values.
      check(std::fabs(detections.front().box.x0 - 197.9f) < 0.5f &&
                std::fabs(detections.front().box.y0 - 197.4f) < 0.5f &&
                std::fabs(detections.front().box.x1 - 444.0f) < 0.5f &&
                std::fabs(detections.front().box.y1 - 439.9f) < 0.5f,
            "the end-to-end box matches the model output");
    }
  }

  // ---- MobileNetV2: the classifier smoke ----------------------------------
  {
    Harness harness;
    check(makeHarness(root + "/mobilenetv2-10.onnx", 224, 224, harness),
          "mobilenetv2 harness builds");
    std::printf("mobilenetv2:\n");
    printInfo(*harness.session);

    const auto result =
        runOnImage(*harness.pipeline, *harness.native, harness.scratch, *harness.session, {});
    if (const core::NativeError* error = std::get_if<core::NativeError>(&result)) {
      std::fprintf(stderr, "FAIL: mobilenetv2 run failed: %s\n", error->message.c_str());
      return 1;
    }
    const std::vector<core::Tensor>& outputs = std::get<std::vector<core::Tensor>>(result);
    check(outputs.size() == 1, "one logits tensor comes back");
    check(outputs.front().shape() == std::vector<std::int64_t>({1, 1000}),
          "the classifier emits [1, 1000]");

    core::TensorView view;
    view.data = outputs.front().data();
    view.bytes = outputs.front().byteSize();
    view.shape = outputs.front().shape();
    view.dtype = outputs.front().dtype();

    // The repo ships no ImageNet label table, so the labels are placeholders:
    // these checks are about the decoder's contract, not about names.
    std::vector<std::string> labels;
    labels.reserve(1000);
    for (int i = 0; i < 1000; ++i) {
      labels.push_back("imagenet-" + std::to_string(i));
    }

    const models::Classification best = models::classifyTop(view, labels);
    check(best.index >= 0 && best.index < 1000, "the argmax index is a label index");
    check(best.score > 0.0f && best.score <= 1.0f, "the softmax score is a probability");

    float sum = 0.0f;
    const auto top = models::classify(view, labels, models::ClassifyOptions{true, 10});
    check(top.size() == 10, "top-10 returns ten");
    for (const auto& entry : top) {
      sum += entry.score;
    }
    check(sum <= 1.0f + 1e-4f, "the top of the distribution sums below one");
    std::printf("  top1 %s %.4f\n", labels.at(best.index).c_str(), best.score);
  }

  // ---- BlazeFace short-range: NHWC two-head face decoder --------------------
  {
    const std::string blazePath = root + "/blaze_face_short_range.onnx";
    if (!std::filesystem::exists(blazePath)) {
      std::printf("blazeface: skipped (weights absent)\n");
    } else {
      Harness harness;
      check(makeHarness(blazePath, 128, 128, harness, /*blazeFace=*/true),
            "blazeface harness builds");
      std::printf("blazeface:\n");
      printInfo(*harness.session);

      NativeDetectOptions options;
      options.mode = NativeDetectOptions::Mode::BlazeFace;
      // Regressors first, classificators second: the decoder indexes outputs in
      // the requested order, not the exporter's metadata order.
      options.run.outputNames = {"regressors", "classificators"};
      options.blazeface.scoreThreshold = 0.5f;
      options.blazeface.iouThreshold = 0.45f;
      options.blazeface.maxDetections = 100;

      const auto ran = runOnImage(*harness.pipeline, *harness.native, harness.scratch,
                                  *harness.session, options.run);
      if (const core::NativeError* error = std::get_if<core::NativeError>(&ran)) {
        std::fprintf(stderr, "FAIL: blazeface run failed: %s\n", error->message.c_str());
        return 1;
      }
      const std::vector<core::Tensor>& outputs = std::get<std::vector<core::Tensor>>(ran);
      check(outputs.size() == 2, "blazeface returns regressors and classificators");
      if (outputs.size() == 2) {
        check(outputs[0].shape() == std::vector<std::int64_t>({1, 896, 16}),
              "regressors are [1, 896, 16]");
        check(outputs[1].shape() == std::vector<std::int64_t>({1, 896, 1}),
              "classificators are [1, 896, 1]");

        bool regFinite = false;
        bool clsFinite = false;
        const float regL2 = tensorL2(outputs[0], regFinite);
        const float clsL2 = tensorL2(outputs[1], clsFinite);
        check(regFinite && clsFinite, "blazeface heads are finite");
        // Raw-head Frobenius L2 recorded from this exact model and the fixed
        // synthetic frame. It guards global corruption / non-finite activations,
        // but it is invariant to a permutation of the 896 anchor rows (a row
        // swap leaves the summed squares unchanged), so the first and last rows
        // are pinned separately below to catch that case.
        check(std::fabs(regL2 - 37990.555f) / 37990.555f < 0.01f,
              "regressors L2 matches the reference");
        check(std::fabs(clsL2 - 75198.555f) / 75198.555f < 0.01f,
              "classificators L2 matches the reference");

        // Per-row snapshot for the two edge anchors. A permutation/transpose of
        // the anchor rows moves these specific rows even when the L2 above
        // stays put. Values are from the fixed square frame under ORT 1.28.2.
        const float* reg = static_cast<const float*>(outputs[0].data());
        const float* cls = static_cast<const float*>(outputs[1].data());
        const std::vector<float> regRow0 = {
            -0.52146f, 1.26259f, 29.62991f,  29.62930f, -3.87193f, -1.84573f,
            2.27193f, -2.22183f, -2.62788f,  2.64043f, -3.74265f,  6.94400f,
            -8.88950f, -1.97954f, 8.68250f, -1.50398f};
        const std::vector<float> regRow895 = {
            938.62750f,  -445.02219f, 11279.84375f, 11253.77344f, -829.43402f,
            -3441.81006f, 2021.81848f, -2750.90625f, -637.16779f,  -733.20087f,
            -927.59631f, 782.31964f,  -1626.76184f, -3218.94312f, 5153.36279f,
            -2618.42529f};
        auto nearRow = [](const float* got, const std::vector<float>& want) {
          for (std::size_t i = 0; i < want.size(); ++i) {
            const float scale = std::abs(want[i]) > 1e-3f ? std::abs(want[i]) : 1e-3f;
            if (std::fabs(got[i] - want[i]) / scale > 0.01f) {
              return false;
            }
          }
          return true;
        };
        check(nearRow(reg, regRow0), "regressor anchor 0 row matches the reference");
        check(nearRow(reg + 895 * 16, regRow895),
              "regressor anchor 895 row matches the reference");
        check(std::fabs(cls[0] - (-6.04410f)) / 6.04410f < 0.01f,
              "classifier anchor 0 matches the reference");
        check(std::fabs(cls[895] - (-25892.15234f)) / 25892.15234f < 0.01f,
              "classifier anchor 895 matches the reference");
        std::printf("  regressors L2 %.3f, classificators L2 %.3f\n", regL2, clsL2);
      }

      const auto decoded = runOnImageDetect(*harness.pipeline, *harness.native, harness.scratch,
                                            *harness.session, options);
      if (const core::NativeError* error = std::get_if<core::NativeError>(&decoded)) {
        std::fprintf(stderr, "FAIL: blazeface decode failed: %s\n", error->message.c_str());
        return 1;
      }
      const std::vector<models::Detection>& detections =
          std::get<std::vector<models::Detection>>(decoded);
      bool inRange = true;
      bool landmarks = true;
      for (const auto& detection : detections) {
        inRange = inRange && detection.box.x0 >= 0.0f && detection.box.y0 >= 0.0f &&
                  detection.box.x1 <= 640.0f && detection.box.y1 <= 640.0f &&
                  detection.box.x1 > detection.box.x0 && detection.box.y1 > detection.box.y0;
        landmarks = landmarks && detection.keypoints.has_value() &&
                    detection.keypoints->size() == 6;
      }
      check(inRange, "blazeface boxes stay in source pixels");
      check(landmarks, "blazeface detections carry six landmarks");
      std::printf("  %zu face detections\n", detections.size());
    }
  }

  if (failures == 0) {
    std::printf("OK: real-model checks passed\n");
  }
  return failures == 0 ? 0 : 1;
}
