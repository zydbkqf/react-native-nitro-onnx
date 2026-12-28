#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "HybridImageEmbedderSpec.hpp"

#include "EmbeddingEngine.hpp"

#include "nitro_onnx/integration/embedder_stage.hpp"

namespace margelo::nitro::onnx::vision {

class ImageEmbedderObject final : public HybridImageEmbedderSpec {
 public:
  ImageEmbedderObject();

  std::shared_ptr<Promise<void>> loadFromFile(const std::string& path,
                                              const std::optional<EmbedderConfig>& config) override;
  std::shared_ptr<Promise<void>> loadFromBytes(const std::shared_ptr<ArrayBuffer>& bytes,
                                               const std::optional<EmbedderConfig>& config) override;

  DetectorState getState() override;
  void unload() override;

  std::vector<ExecutionEvidence> executionEvidence() override;
  double getDimensions() override;

  // double, not uint64_t: a Nitro `number` maps to double and the override must
  // match the generated signature. Registered lazily, then reused.
  double getStageHandle() override;

  std::shared_ptr<Promise<Embedding>> embedImage(
      const std::shared_ptr<HybridImageSpec>& image) override;
  std::shared_ptr<Promise<std::vector<Embedding>>> embedImages(
      const std::vector<std::shared_ptr<HybridImageSpec>>& images) override;
  std::shared_ptr<Promise<Embedding>> embedFromFile(const std::string& path) override;
  std::shared_ptr<Promise<Embedding>> embedFromBytes(
      const std::shared_ptr<ArrayBuffer>& bytes) override;

 private:
  struct State {
    std::mutex mutex;
    DetectorState state = DetectorState::IDLE;
    std::shared_ptr<EmbeddingEngine> engine;
    std::uint64_t generation = 0;
  };

  std::shared_ptr<Promise<void>> load(std::vector<std::uint8_t> bytes, std::string path,
                                      const std::optional<EmbedderConfig>& config);
  std::shared_ptr<Promise<Embedding>> embed(std::vector<std::uint8_t> bytes, std::string path,
                                            std::shared_ptr<HybridImageSpec> image);

  static Embedding toJs(const std::vector<float>& values);

  class StageBackend final : public nitro_onnx::integration::IEmbedderBackend {
   public:
    explicit StageBackend(std::shared_ptr<EmbeddingEngine> engine);

    nitro_onnx::core::NativeResult<std::vector<float>> embed(
        const std::shared_ptr<nitro_onnx::vision::NativeImage>& image) override;

   private:
    std::shared_ptr<EmbeddingEngine> engine_;
  };

  // Owned, not temporary: `stageHandleOf` only stores a weak reference, so an
  // object that dropped this immediately would hand out a dead handle.
  std::mutex stageMutex;
  std::shared_ptr<nitro_onnx::integration::EmbedderStage> stage;
  std::shared_ptr<EmbeddingEngine> stageEngine_;
  std::uint64_t stageHandle_ = 0;

  std::shared_ptr<State> state_ = std::make_shared<State>();
};

}  // namespace margelo::nitro::onnx::vision
