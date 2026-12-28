#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "HybridSegmenterSpec.hpp"
#include "ImageObject.hpp"

#include "nitro_onnx/integration/segmenter_stage.hpp"
#include "nitro_onnx/session/native_session.hpp"
#include "nitro_onnx/vision/native_access.hpp"
#include "nitro_onnx/vision/preprocess.hpp"

namespace margelo::nitro::onnx::vision {

class SegmenterObject final : public HybridSegmenterSpec {
 public:
  SegmenterObject();

  std::shared_ptr<Promise<void>> loadFromFile(
      const std::string& path, const std::optional<SegmenterConfig>& config) override;
  std::shared_ptr<Promise<void>> loadFromBytes(
      const std::shared_ptr<ArrayBuffer>& bytes,
      const std::optional<SegmenterConfig>& config) override;
  void unload() override;

  std::vector<ExecutionEvidence> executionEvidence() override;

  DetectorState getState() override;

  // double, not uint64_t: a Nitro `number` maps to double and the override must
  // match the generated signature. Registered lazily, then reused.
  double getStageHandle() override;

  std::shared_ptr<Promise<std::vector<Segmentation>>> segmentImage(
      const std::shared_ptr<HybridImageSpec>& image,
      const std::optional<SegmentOptions>& options) override;
  std::shared_ptr<Promise<std::vector<Segmentation>>> segmentFromFile(
      const std::string& path, const std::optional<SegmentOptions>& options) override;
  std::shared_ptr<Promise<std::vector<Segmentation>>> segmentFromBytes(
      const std::shared_ptr<ArrayBuffer>& bytes,
      const std::optional<SegmentOptions>& options) override;

 private:
  struct Params {
    float scoreThreshold = 0.25f;
    float iouThreshold = 0.45f;
    float maskThreshold = 0.5f;
    std::int32_t maxDetections = 100;
    std::int32_t maxMaskExtent = 512;
  };

  struct Loaded {
    std::shared_ptr<nitro_onnx::session::NativeSession> session;
    std::vector<std::string> labels;
    nitro_onnx::vision::PreprocessOptions preprocess;
    std::string inputName;
    std::string predictionName;
    std::string prototypeName;
    Params params;
    std::mutex compileMutex;
    nitro_onnx::vision::PreprocessPlan plan;
    std::shared_ptr<nitro_onnx::vision::NativePipeline> pipeline;
    bool sourceKnown = false;
    std::int32_t sourceWidth = 0;
    std::int32_t sourceHeight = 0;
    nitro_onnx::vision::PixelFormat sourceFormat = nitro_onnx::vision::PixelFormat::Unknown;
  };

  struct State {
    std::mutex mutex;
    DetectorState state = DetectorState::IDLE;
    std::shared_ptr<Loaded> loaded;
    // Bumped by every load and unload. A worker only commits when its
    // generation is still current, so a late load cannot overwrite a newer
    // model or resurrect one after unload().
    std::uint64_t generation = 0;
  };

  std::shared_ptr<Promise<void>> load(std::vector<std::uint8_t> bytes, std::string path,
                                      const std::optional<SegmenterConfig>& config);
  static Params resolveParams(const Loaded& loaded, const std::optional<SegmentOptions>& options);
  // Native-typed variant: the stage hands this straight to the camera, without
  // a round trip through the JS-facing struct and its ArrayBuffer.
  static std::vector<nitro_onnx::models::Segmentation> runSegmentModels(
      const std::shared_ptr<Loaded>& loaded,
      const std::shared_ptr<nitro_onnx::vision::NativeImage>& image, const Params& params);
  static std::vector<Segmentation> runSegment(const std::shared_ptr<Loaded>& loaded,
                                              const std::shared_ptr<nitro_onnx::vision::NativeImage>& image,
                                              const Params& params);
  std::shared_ptr<Promise<std::vector<Segmentation>>> segment(
      std::vector<std::uint8_t> bytes, std::string path,
      const std::optional<SegmentOptions>& options);

  class StageBackend final : public nitro_onnx::integration::ISegmenterBackend {
   public:
    explicit StageBackend(std::shared_ptr<Loaded> loaded);

    nitro_onnx::core::NativeResult<std::vector<nitro_onnx::models::Segmentation>> segment(
        const std::shared_ptr<nitro_onnx::vision::NativeImage>& image) override;

   private:
    std::shared_ptr<Loaded> loaded_;
  };

  // Owned, not temporary: `stageHandleOf` only stores a weak reference, so an
  // object that dropped this immediately would hand out a dead handle.
  std::mutex stageMutex;
  std::shared_ptr<nitro_onnx::integration::SegmenterStage> stage;
  std::shared_ptr<Loaded> stageLoaded_;
  std::uint64_t stageHandle_ = 0;

  std::shared_ptr<State> state_ = std::make_shared<State>();
};

}  // namespace margelo::nitro::onnx::vision
