#pragma once

#include <memory>
#include <string>
#include <cstdint>
#include <string_view>
#include <vector>

#include "nitro_onnx/core/native_result.hpp"
#include "nitro_onnx/integration/export.hpp"
#include "nitro_onnx/models/detection.hpp"
#include "nitro_onnx/vision/pipeline_stage.hpp"

namespace nitro_onnx::integration {

// Context keys spelled once. A producer and a consumer that disagree by a
// character would fail at runtime, in a frame, with no stack trace.
namespace stage_keys {
inline constexpr std::string_view kDetections = "detections";
inline constexpr std::string_view kImageWidth = "imageWidth";
inline constexpr std::string_view kImageHeight = "imageHeight";
// Clockwise degrees a host applied to reach the upright image, published per
// frame by the camera adapter. Declared here rather than in a stage header: it
// describes the frame, and every stage that reasons about orientation reads it.
inline constexpr std::string_view kFrameRotation = "frameRotation";
}  // namespace stage_keys

// What a detector stage needs from the object that owns the session.
//
// The split exists because compiling and caching the preprocess plan (and
// deciding when a source extent change invalidates it) is the hybrid object's
// business; the stage only knows the protocol around it. Keeping that here
// instead of inside the stage is the difference between an adapter and a second
// copy of the model logic.
class NITRO_ONNX_INTEGRATION_API IDetectorBackend {
 public:
  virtual ~IDetectorBackend() = default;
  // Takes the same handle the stage received rather than a reference: the
  // backend hands it straight to the plan, which needs the shared owner anyway.
  // `frameMatrix` is the matrix the capture adapter declared for this frame. It
  // wins over the one baked into the model config, which cannot see a per-frame
  // fact: the same detector runs on whatever source the pipeline feeds it, and
  // the source is what knows its own chroma convention.
  //
  // `frameRotation` is the same per-frame declaration for orientation: clockwise
  // degrees that turn the buffer upright. A detector can undo it in tensor space
  // and hand the boxes back in buffer pixels, which is the only way to give a
  // sideways camera stream to a model trained on upright pictures without
  // rotating a YUV plane.
  virtual core::NativeResult<std::vector<models::Detection>> detect(
      const std::shared_ptr<vision::NativeImage>& image,
      const std::optional<vision::YuvMatrix>& frameMatrix = std::nullopt,
      std::int32_t frameRotation = 0) = 0;
};

// Runs one detector over the frame and writes its boxes into the context.
//
// It writes, and never reads back, `detections`: a stage that overwrites a key
// it also consumes would make ordering matter in a way the contract does not
// state. `imageWidth` / `imageHeight` are written because the next stage needs
// the source extent the boxes came back in.
class NITRO_ONNX_INTEGRATION_API DetectorStage final : public vision::IPipelineStage {
 public:
  explicit DetectorStage(std::shared_ptr<IDetectorBackend> backend);

  core::NativeStatus run(const std::shared_ptr<vision::NativeImage>& image,
                         const std::shared_ptr<margelo::nitro::AnyMap>& context,
                         vision::IPayloadSink* sink = nullptr) override;

 private:
  std::shared_ptr<IDetectorBackend> backend_;
};

// The value format of `detections`, shared by every stage that produces or
// consumes it. An object per box, `AnyValue`'s domain has no vector<float> and
// no hybrid object, so a box is flattened rather than nested behind a handle.
void writeDetections(const std::shared_ptr<margelo::nitro::AnyMap>& context,
                     const std::vector<models::Detection>& detections);

// Empty when the key is absent or not an array. Malformed entries are skipped,
// not fatal: a partial result is still worth something to the next stage.
std::vector<models::Detection> readDetections(const std::shared_ptr<margelo::nitro::AnyMap>& context);

}  // namespace nitro_onnx::integration
