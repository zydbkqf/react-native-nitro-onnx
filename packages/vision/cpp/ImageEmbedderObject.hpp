#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "HybridImageEmbedderSpec.hpp"

#include "EmbeddingEngine.hpp"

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
  double getDimensions() override;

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

  std::shared_ptr<State> state_ = std::make_shared<State>();
};

}  // namespace margelo::nitro::onnx::vision
