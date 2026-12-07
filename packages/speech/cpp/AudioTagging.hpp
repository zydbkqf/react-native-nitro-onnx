// ------------------------------------------------------------------------------
// AudioTagging.hpp
// Nitro wrapper around AudioTaggingEngine.
// ------------------------------------------------------------------------------
#pragma once

#include "LoadOrder.hpp"
#include "AudioFileLimits.hpp"

#include "AudioTaggingEngine.hpp"

#include <NitroModules/Promise.hpp>
#include <NitroModules/HybridObject.hpp>
#include <HybridAudioTaggingSpec.hpp>

#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace margelo::nitro::onnx::speech {

class AudioTagging : public HybridAudioTaggingSpec {
 public:
  static constexpr auto TAG = "AudioTagging";

  AudioTagging();
  ~AudioTagging() override;

  std::shared_ptr<Promise<void>> load(const AudioTaggingConfig& config) override;
  bool isLoaded() override;
  std::shared_ptr<Promise<std::vector<AudioTaggingEvent>>> tag(
      const std::shared_ptr<ArrayBuffer>& samples,
      std::optional<double> topK) override;
  std::shared_ptr<Promise<std::vector<AudioTaggingEvent>>> tagFile(
      const std::string& path, std::optional<double> topK,
      const std::optional<AudioReadLimits>& limits) override;
  std::shared_ptr<Promise<void>> unload() override;

 private:
  AudioTaggingEngine engine_;
  LoadOrder loadOrder_;
};

}  // namespace margelo::nitro::onnx::speech
