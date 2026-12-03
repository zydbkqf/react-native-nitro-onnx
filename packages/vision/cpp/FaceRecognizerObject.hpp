#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "HybridFaceRecognizerSpec.hpp"

#include "EmbeddingEngine.hpp"

namespace margelo::nitro::onnx::vision {

class FaceRecognizerObject final : public HybridFaceRecognizerSpec {
 public:
  FaceRecognizerObject();

  std::shared_ptr<Promise<void>> loadFromFile(
      const std::string& path, const std::optional<FaceRecognizerConfig>& config) override;
  std::shared_ptr<Promise<void>> loadFromBytes(
      const std::shared_ptr<ArrayBuffer>& bytes,
      const std::optional<FaceRecognizerConfig>& config) override;

  DetectorState getState() override;
  void unload() override;
  double getDimensions() override;

  std::shared_ptr<Promise<std::vector<Embedding>>> recognizeImage(
      const std::shared_ptr<HybridImageSpec>& image,
      const std::vector<FaceRegion>& faces) override;
  std::shared_ptr<Promise<std::vector<Embedding>>> recognizeFromFile(
      const std::string& path, const std::vector<FaceRegion>& faces) override;
  std::shared_ptr<Promise<std::vector<Embedding>>> recognizeFromBytes(
      const std::shared_ptr<ArrayBuffer>& bytes, const std::vector<FaceRegion>& faces) override;

 private:
  struct State {
    std::mutex mutex;
    DetectorState state = DetectorState::IDLE;
    std::shared_ptr<EmbeddingEngine> engine;
    std::uint64_t generation = 0;
  };

  std::shared_ptr<Promise<void>> load(std::vector<std::uint8_t> bytes, std::string path,
                                      const std::optional<FaceRecognizerConfig>& config);
  std::shared_ptr<Promise<std::vector<Embedding>>> recognize(
      std::vector<std::uint8_t> bytes, std::string path,
      std::shared_ptr<HybridImageSpec> image, std::vector<FaceRegion> faces);

  static Embedding toJs(const std::vector<float>& values);

  std::shared_ptr<State> state_ = std::make_shared<State>();
};

}  // namespace margelo::nitro::onnx::vision
