// ------------------------------------------------------------------------------
// SpeakerManager.hpp
// ------------------------------------------------------------------------------
#pragma once

#include "LoadOrder.hpp"
#include "AudioFileLimits.hpp"

#include "SpeakerEngine.hpp"

#include <NitroModules/Promise.hpp>
#include <NitroModules/HybridObject.hpp>
#include <HybridSpeakerManagerSpec.hpp>

#include <memory>
#include <string>

namespace margelo::nitro::onnx::speech {

class SpeakerManager : public HybridSpeakerManagerSpec {
 public:
  static constexpr auto TAG = "SpeakerManager";

  SpeakerManager();
  ~SpeakerManager() override;

  std::shared_ptr<Promise<void>> load(const SpeakerEmbeddingConfig& config) override;
  bool isLoaded() override;
  std::shared_ptr<Promise<std::shared_ptr<ArrayBuffer>>> computeEmbedding(
      const std::shared_ptr<ArrayBuffer>& samples) override;
  /** Embedding dimension of the loaded model; 0 when nothing is loaded. */
  double dim() override;
  /** Stored embedding of an enrolled speaker (mono f32 bytes). */
  std::shared_ptr<Promise<std::shared_ptr<ArrayBuffer>>> getEmbedding(const std::string& id) override;
  std::shared_ptr<Promise<RegisteredSpeaker>> registerSpeaker(
      const std::string& id,
      const std::string& name,
      const std::shared_ptr<ArrayBuffer>& embedding) override;
  std::shared_ptr<Promise<RegisteredSpeaker>> registerSpeakerFromFile(
      const std::string& id,
      const std::string& name,
      const std::string& path,
      const std::optional<AudioReadLimits>& limits) override;
  std::shared_ptr<Promise<std::vector<RegisteredSpeaker>>> listSpeakers() override;
  std::shared_ptr<Promise<void>> removeSpeaker(const std::string& id) override;
  std::shared_ptr<Promise<std::string>> search(
      const std::shared_ptr<ArrayBuffer>& embedding, double threshold) override;
  std::shared_ptr<Promise<bool>> verify(
      const std::string& id, const std::shared_ptr<ArrayBuffer>& embedding, double threshold) override;
  std::shared_ptr<Promise<std::vector<SpeakerMatch>>> getBestMatches(
      const std::shared_ptr<ArrayBuffer>& embedding, double threshold, double n) override;
  std::shared_ptr<Promise<void>> unload() override;

 private:
  SpeakerEngine engine_;
  LoadOrder loadOrder_;
};

}  // namespace margelo::nitro::onnx::speech
