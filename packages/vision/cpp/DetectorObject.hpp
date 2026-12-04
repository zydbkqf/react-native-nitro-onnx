#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "HybridDetectorSpec.hpp"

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

  DetectorState getState() override;
  std::vector<std::string> getLabels() override;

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
    float scoreThreshold = 0.25f;
    float iouThreshold = 0.45f;
    std::int32_t maxDetections = 300;
    bool endToEnd = false;

    // The plan depends on the source extent, which is unknown until the first
    // frame unless the caller declared it. Compilation is the only mutable step.
    std::mutex compileMutex;
    nitro_onnx::vision::PreprocessPlan plan;
    std::shared_ptr<nitro_onnx::vision::NativePipeline> pipeline;
    bool sourceKnown = false;
    std::int32_t sourceWidth = 0;
    std::int32_t sourceHeight = 0;
    nitro_onnx::vision::PixelFormat sourceFormat = nitro_onnx::vision::PixelFormat::Unknown;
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
  };

  static DetectParams resolveParams(const Loaded& loaded,
                                    const std::optional<DetectOptions>& options);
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

};

}  // namespace margelo::nitro::onnx::vision
