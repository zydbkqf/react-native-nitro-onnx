#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "HybridDetectorSpec.hpp"

#include "nitro_onnx/integration/detector_stage.hpp"
#include "nitro_onnx/models/blazeface.hpp"
#include "nitro_onnx/models/document.hpp"
#include "nitro_onnx/session/native_session.hpp"
#include "nitro_onnx/vision/native_access.hpp"
#include "nitro_onnx/vision/preprocess.hpp"

namespace margelo::nitro::onnx::vision {

class DetectorObject final : public HybridDetectorSpec {
 public:
  DetectorObject();

  std::shared_ptr<Promise<void>> loadFromFile(const std::string& path,
                                              const std::optional<DetectorConfig>& config) override;
  std::shared_ptr<Promise<void>> loadFromBytes(const std::shared_ptr<ArrayBuffer>& bytes,
                                               const std::optional<DetectorConfig>& config) override;
  void unload() override;

  std::vector<ExecutionEvidence> executionEvidence() override;

  DetectorState getState() override;
  std::vector<std::string> getLabels() override;

  // The camera pipeline carries this number, not the hybrid object: a Nitro
  // spec method table cannot name another package's types. The registry keeps a
  // weak reference, so the stage — and the session it runs on — dies with this
  // object. Registered lazily on first read, then reused.
  // double, not uint64_t: a Nitro `number` maps to double, and the override must
  // match the generated signature. Handles are a monotonic counter that never
  // reaches 2^53, so nothing is lost in the cast.
  double getStageHandle() override;

  std::shared_ptr<Promise<std::vector<Detection>>> detectFromFile(
      const std::string& path, const std::optional<DetectOptions>& options) override;
  std::shared_ptr<Promise<std::vector<Detection>>> detectFromBytes(
      const std::shared_ptr<ArrayBuffer>& bytes,
      const std::optional<DetectOptions>& options) override;
  std::shared_ptr<Promise<std::vector<Detection>>> detectImage(
      const std::shared_ptr<HybridImageSpec>& image,
      const std::optional<DetectOptions>& options) override;

 private:
  // Everything a frame needs, snapshotted at load time. A reload replaces this
  // wholesale, so a detect already in flight keeps the model it started with.
  struct Loaded {
    DetectorType type = DetectorType::YOLO;
    std::shared_ptr<nitro_onnx::session::NativeSession> session;
    std::vector<std::string> labels;
    nitro_onnx::vision::PreprocessOptions preprocess;
    std::string inputName;
    std::string outputName;
    std::string auxOutputName;
    bool normalizedCoordinates = true;
    nitro_onnx::models::DocumentMaskOptions documentMask;
    // How the blazeface classificator score is interpreted. Omitted config
    // defaults to Sigmoid (the verified MediaPipe short-range logit export);
    // Auto only retains the legacy max>1 heuristic for unknown exports.
    nitro_onnx::models::BlazeFaceScoreActivation blazefaceActivation =
        nitro_onnx::models::BlazeFaceScoreActivation::Sigmoid;
    float scoreThreshold = 0.25f;
    float iouThreshold = 0.45f;
    std::int32_t maxDetections = 300;
    bool endToEnd = false;
    // Sorted and unique. Empty means every class is kept; the filter is applied
    // after decoding, so it never changes what the model sees.
    std::vector<std::int32_t> classes;

    // The plan depends on the source extent, which is unknown until the first
    // frame unless the caller declared it. Compilation is the only mutable step.
    std::mutex compileMutex;
    nitro_onnx::vision::PreprocessPlan plan;
    std::shared_ptr<nitro_onnx::vision::NativePipeline> pipeline;
    bool sourceKnown = false;
    std::int32_t sourceWidth = 0;
    std::int32_t sourceHeight = 0;
    nitro_onnx::vision::PixelFormat sourceFormat = nitro_onnx::vision::PixelFormat::Unknown;
    // The matrix the cached plan was compiled with. A frame that declares a
    // different one (another source) invalidates the plan like a size change does.
    std::optional<nitro_onnx::vision::YuvMatrix> planMatrix;
  };

  std::shared_ptr<Promise<void>> load(std::vector<std::uint8_t> bytes, std::string path,
                                      const std::optional<DetectorConfig>& config);

  struct DetectParams {
    float scoreThreshold = 0.25f;
    float iouThreshold = 0.45f;
    std::int32_t maxDetections = 300;
    std::string outputName;
    bool endToEnd = false;
    bool paddleDb = false;
    // Already resolved: the per-call override when given, else the load default.
    std::vector<std::int32_t> classes;
  };

  static DetectParams resolveParams(const Loaded& loaded,
                                    const std::optional<DetectOptions>& options);
  // The decoder's own result. Static for the same reason as runDetect, and split
  // from it so a pipeline stage gets the boxes without the hybrid wrappers.
  static nitro_onnx::core::NativeResult<std::vector<nitro_onnx::models::Detection>>
  decodeDetections(const std::shared_ptr<Loaded>& loaded,
                   const std::shared_ptr<nitro_onnx::vision::NativeImage>& image,
                   const DetectParams& params,
                   const std::optional<nitro_onnx::vision::YuvMatrix>& matrixOverride = std::nullopt,
                   std::int32_t frameRotation = 0);

  // Static: a running detect must not depend on the JS-visible object staying
  // alive. Everything it needs is in `loaded`, `image` and `params`.
  static std::vector<Detection> runDetect(
      const std::shared_ptr<Loaded>& loaded,
      const std::shared_ptr<nitro_onnx::vision::NativeImage>& image, const DetectParams& params);

  std::shared_ptr<Promise<std::vector<Detection>>> detect(
      std::vector<std::uint8_t> bytes, std::string path,
      const std::optional<DetectOptions>& options);

  // Owned by the object but also captured by the load worker, so a load that
  // outlives the JS handle can still finish without touching a destroyed `this`.
  struct State {
    std::mutex mutex;
    DetectorState state = DetectorState::IDLE;
    std::shared_ptr<Loaded> loaded;
    // Bumped for every load request. A worker only commits when its generation
    // is still current, so an older load cannot overwrite a newer one or clear it.
    std::uint64_t generation = 0;
  };

  std::shared_ptr<State> state_ = std::make_shared<State>();

  // The stage owns the model it was built from. A reload creates a new stage and
  // a new handle; pipelines already installed keep running the old model until
  // they are replaced, instead of silently picking up the new weights.
  class StageBackend final : public nitro_onnx::integration::IDetectorBackend {
   public:
    explicit StageBackend(std::shared_ptr<Loaded> loaded);

    nitro_onnx::core::NativeResult<std::vector<nitro_onnx::models::Detection>> detect(
        const std::shared_ptr<nitro_onnx::vision::NativeImage>& image,
        const std::optional<nitro_onnx::vision::YuvMatrix>& frameMatrix = std::nullopt,
        std::int32_t frameRotation = 0) override;

   private:
    std::shared_ptr<Loaded> loaded_;
  };

  // Owned, not temporary: `stageHandleOf` only stores a weak reference, so an
  // object that dropped this immediately would hand out a dead handle.
  std::mutex stageMutex;
  std::shared_ptr<nitro_onnx::integration::DetectorStage> stage;
  std::shared_ptr<Loaded> stageLoaded_;
  std::uint64_t stageHandle_ = 0;
};

}  // namespace margelo::nitro::onnx::vision
