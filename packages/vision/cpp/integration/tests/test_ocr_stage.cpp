// ------------------------------------------------------------------------------
// The OCR stage on its own: what it reads from the context, what it writes back,
// and the cases that must fail instead of producing a plausible-looking line.
// No model and no ONNX Runtime — a recording backend stands in for the session,
// so this runs on any machine, exactly like the detector stage's host checks
// minus the inference.
// ------------------------------------------------------------------------------
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <NitroModules/AnyMap.hpp>

#include "nitro_onnx/integration/detector_stage.hpp"
#include "nitro_onnx/integration/ocr_stage.hpp"
#include "nitro_onnx/models/ocr.hpp"
#include "nitro_onnx/vision/vision.hpp"

using namespace nitro_onnx;
using namespace nitro_onnx::integration;
using margelo::nitro::AnyMap;

namespace {

int failures = 0;

void check(bool condition, const std::string& label) {
  if (!condition) {
    ++failures;
    std::fprintf(stderr, "FAIL: %s\n", label.c_str());
  }
}

vision::ImageBuffer makeImage() {
  constexpr std::int32_t width = 64;
  constexpr std::int32_t height = 64;
  vision::ImageBuffer buffer = vision::ImageBuffer::alloc(width, height, vision::PixelFormat::RGB888);
  auto view = buffer.mutableView();
  const auto& plane = view.planes[0];
  for (std::int32_t y = 0; y < height; ++y) {
    for (std::int32_t x = 0; x < width; ++x) {
      std::uint8_t* pixel = plane.data + static_cast<std::size_t>(y) * plane.rowStride +
                            static_cast<std::size_t>(x) * plane.pixelStride;
      pixel[0] = static_cast<std::uint8_t>(x);
      pixel[1] = static_cast<std::uint8_t>(y);
      pixel[2] = 64;
    }
  }
  return buffer;
}

std::shared_ptr<AnyMap> contextWithDetections(const std::vector<vision::BoxF>& boxes) {
  const auto context = AnyMap::make();
  std::vector<models::Detection> detections;
  detections.reserve(boxes.size());
  for (const auto& box : boxes) {
    models::Detection detection;
    detection.classId = 0;
    detection.score = 0.5f;
    detection.box = box;
    detections.push_back(detection);
  }
  writeDetections(context, detections);
  return context;
}

// A detector that emits its own geometry, like the Paddle DB one: the quad has
// to survive the context so the recogniser can rectify a rotated line.
std::shared_ptr<AnyMap> contextWithQuad(const vision::BoxF& bounds, const models::Quad& quad) {
  const auto context = AnyMap::make();
  models::Detection detection;
  detection.classId = 0;
  detection.score = 0.9f;
  detection.box = bounds;
  detection.quad = quad;
  writeDetections(context, std::vector<models::Detection>{detection});
  return context;
}

// Stands in for the hybrid object: records what the stage asked for and answers
// with one line per region, so the round trip is checkable value by value.
class RecordingBackend final : public IOcrBackend {
 public:
  core::NativeResult<std::vector<models::RecognizedLine>> recognize(
      const std::shared_ptr<vision::NativeImage>& image,
      const std::vector<OcrRegion>& regions, const OcrStageOptions& options) override {
    calls.push_back(regions);
    lastOptions = options;
    lastImage = image;
    if (fail) {
      return core::NativeError{core::Error::Code::InferenceFailed, "synthetic failure"};
    }
    std::vector<models::RecognizedLine> lines;
    lines.reserve(regions.size());
    for (const auto& region : regions) {
      models::RecognizedLine line;
      line.text = "line" + std::to_string(lines.size());
      line.score = 0.75f;
      line.box = region.bounds;
      line.rotation = 0;
      lines.push_back(std::move(line));
    }
    return lines;
  }

  bool fail = false;
  OcrStageOptions lastOptions;
  std::vector<std::vector<OcrRegion>> calls;
  std::weak_ptr<vision::NativeImage> lastImage;
};

bool isErrorWithCode(const core::NativeStatus& status, core::Error::Code code) {
  const auto* error = std::get_if<core::NativeError>(&status);
  return error != nullptr && error->code == code;
}

}  // namespace

int main() {
  const auto image = vision::nativeImage(std::make_shared<vision::ImageBuffer>(makeImage()));
  check(image != nullptr, "image built");

  // --- Guards ----------------------------------------------------------------
  {
    std::shared_ptr<IOcrBackend> backend = std::make_shared<RecordingBackend>();
    OcrStage stage(backend);
    check(isErrorWithCode(stage.run(nullptr, AnyMap::make()), core::Error::Code::InvalidArgument),
          "null image is an argument error");
    check(isErrorWithCode(stage.run(image, nullptr), core::Error::Code::InvalidArgument),
          "null context is an argument error");
  }
  {
    OcrStage stage(nullptr);
    check(isErrorWithCode(stage.run(image, AnyMap::make()), core::Error::Code::InvalidArgument),
          "no backend is an argument error");
  }

  // --- Missing pipeline link -------------------------------------------------
  {
    const auto backend = std::make_shared<RecordingBackend>();
    OcrStage stage(backend);
    const auto context = AnyMap::make();
    const auto status = stage.run(image, context);
    const auto* error = std::get_if<core::NativeError>(&status);
    check(error != nullptr && error->code == core::Error::Code::InvalidArgument,
          "absent detections is an argument error, not an empty result");
    check(error != nullptr && error->message.find("detections") != std::string::npos,
          "the message names the missing key");
    check(backend->calls.empty(), "backend is never called without a detector");
    check(context->getMap().count(std::string(stage_keys::kText)) == 0, "no text written on failure");
  }

  // --- A frame with nothing to read -----------------------------------------
  {
    const auto backend = std::make_shared<RecordingBackend>();
    OcrStage stage(backend);
    const auto context = contextWithDetections({});
    check(stage.run(image, context).index() == 0, "empty detections succeed");
    check(backend->calls.size() == 1, "backend is consulted once");
    check(backend->calls[0].empty(), "no regions were handed over");
    check(context->isArray(std::string(stage_keys::kText)), "text is written as an array");
    check(readTextLines(context).empty(), "text is empty, not absent");
  }

  // --- Round trip ------------------------------------------------------------
  {
    const auto backend = std::make_shared<RecordingBackend>();
    OcrStage stage(backend);
    const auto context = contextWithDetections({vision::BoxF{4.0f, 8.0f, 40.0f, 20.0f},
                                                vision::BoxF{8.0f, 30.0f, 56.0f, 44.0f}});
    check(stage.run(image, context).index() == 0, "two boxes succeed");
    check(backend->calls.size() == 1, "one backend call");
    check(backend->calls[0].size() == 2, "both boxes reached the backend");

    const auto lines = readTextLines(context);
    check(lines.size() == 2, "one line per box");
    check(lines[0].text == "line0" && lines[1].text == "line1", "text order follows the boxes");
    check(lines[0].score > 0.7f && lines[0].score < 0.8f, "score survives the context");
    check(lines[0].box.x0 == 4.0f && lines[0].box.y0 == 8.0f && lines[0].box.x1 == 40.0f &&
              lines[0].box.y1 == 20.0f,
          "geometry survives the context");
    check(lines[1].rotation == 0, "rotation survives the context");
    check(context->isArray(std::string(stage_keys::kDetections)),
          "the stage leaves the detector's output alone");
  }

  // --- A detector that reports its own quad --------------------------------
  {
    const auto backend = std::make_shared<RecordingBackend>();
    OcrStage stage(backend);
    // A vertical text line: the long axis is the one along the characters, so
    // the axis-aligned bounds alone would lose the rotation the warp needs.
    const auto context = contextWithQuad({196.0f, 324.0f, 216.0f, 371.0f},
                                         models::Quad{{196.0f, 324.0f},
                                                      {216.0f, 324.0f},
                                                      {216.0f, 371.0f},
                                                      {196.0f, 371.0f}});
    check(stage.run(image, context).index() == 0, "a quad detection succeeds");
    check(backend->calls.size() == 1 && backend->calls[0].size() == 1, "one region handed over");
    check(backend->calls[0][0].quad.has_value(), "the detector's quad reaches the recogniser");
    check(backend->calls[0][0].bounds.y1 == 371.0f, "bounds travel unchanged");
  }

  // --- The camera's own frame rotation --------------------------------------
  {
    const auto backend = std::make_shared<RecordingBackend>();
    OcrStage stage(backend);
    const auto context = contextWithDetections({vision::BoxF{1.0f, 1.0f, 20.0f, 40.0f}});
    context->setInt64(std::string(stage_keys::kFrameRotation), 90);
    check(stage.run(image, context).index() == 0, "a frame rotation is not a failure");
    check(backend->lastOptions.frameRotation.has_value() &&
              *backend->lastOptions.frameRotation == 90,
          "frameRotation reaches the recogniser");
  }
  {
    const auto backend = std::make_shared<RecordingBackend>();
    OcrStage stage(backend);
    const auto context = contextWithDetections({vision::BoxF{1.0f, 1.0f, 20.0f, 40.0f}});
    context->setInt64(std::string(stage_keys::kFrameRotation), 90);
    check(stage.run(image, context).index() == 0, "rotation present");
    const auto bare = contextWithDetections({vision::BoxF{1.0f, 1.0f, 20.0f, 40.0f}});
    const auto second = std::make_shared<RecordingBackend>();
    OcrStage other(second);
    check(other.run(image, bare).index() == 0, "rotation absent");
    check(!second->lastOptions.frameRotation.has_value(),
          "an absent rotation stays absent, so the stage keeps its fallback");
  }

  // --- Degenerate boxes ------------------------------------------------------
  {
    const auto backend = std::make_shared<RecordingBackend>();
    OcrStage stage(backend);
    // Inverted and zero-extent boxes are what a broken decoder emits; one bad
    // entry must cost one line, not the whole frame.
    const auto context = contextWithDetections({vision::BoxF{10.0f, 10.0f, 10.0f, 20.0f},
                                                vision::BoxF{20.0f, 30.0f, 10.0f, 40.0f},
                                                vision::BoxF{2.0f, 2.0f, 30.0f, 18.0f}});
    check(stage.run(image, context).index() == 0, "a frame with degenerate boxes still succeeds");
    check(backend->calls.size() == 1 && backend->calls[0].size() == 1,
          "only the usable box is handed over");
    check(readTextLines(context).size() == 1, "one line for the one usable box");
  }

  // --- Backend failures ------------------------------------------------------
  {
    const auto backend = std::make_shared<RecordingBackend>();
    backend->fail = true;
    OcrStage stage(backend);
    const auto context = contextWithDetections({vision::BoxF{1.0f, 1.0f, 20.0f, 10.0f}});
    const auto status = stage.run(image, context);
    check(isErrorWithCode(status, core::Error::Code::InferenceFailed),
          "the backend's code travels unchanged");
    check(context->getMap().count(std::string(stage_keys::kText)) == 0,
          "a failed stage writes no text");
    check(context->isArray(std::string(stage_keys::kDetections)),
          "a failed stage still keeps the detector's output");
  }

  // --- Two links in a row ----------------------------------------------------
  // The point of D3: what the detector writes is exactly what the recogniser
  // reads. A detector that answers with fixed boxes keeps the only variable here
  // the contract between the two stages.
  {
    class FixedDetector final : public IDetectorBackend {
     public:
      core::NativeResult<std::vector<models::Detection>> detect(
          const std::shared_ptr<vision::NativeImage>&,
          const std::optional<vision::YuvMatrix>& /*frameMatrix*/) override {
        std::vector<models::Detection> detections;
        for (int index = 0; index < 2; ++index) {
          models::Detection detection;
          detection.classId = index;
          detection.score = 0.6f;
          const float start = static_cast<float>(index * 10 + 1);
          detection.box = vision::BoxF{start, 3.0f, start + 8.0f, 12.0f};
          detections.push_back(detection);
        }
        return detections;
      }
    };

    const auto backend = std::make_shared<RecordingBackend>();
    DetectorStage detectorStage(std::make_shared<FixedDetector>());
    OcrStage ocrStage(backend);
    const auto context = AnyMap::make();

    check(detectorStage.run(image, context).index() == 0, "detector link succeeds");
    check(context->isArray(std::string(stage_keys::kDetections)), "detector wrote detections");
    check(ocrStage.run(image, context).index() == 0, "ocr link accepts the detector's output");

    const auto lines = readTextLines(context);
    check(lines.size() == 2, "one line per detection");
    check(backend->calls.size() == 1 && backend->calls[0].size() == 2,
          "both boxes reached the recogniser");
    check(lines[1].box.x0 == 11.0f && lines[1].box.x1 == 19.0f,
          "box geometry is unchanged end to end");
    check(context->getMap().count(std::string(stage_keys::kImageWidth)) > 0,
          "the detector still publishes the source extent");
  }

  if (failures == 0) {
    std::printf("ocr stage: all checks passed\n");
    return 0;
  }
  std::fprintf(stderr, "ocr stage: %d check(s) failed\n", failures);
  return 1;
}
