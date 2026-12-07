// ------------------------------------------------------------------------------
// SpeakerDiarization.hpp
// ------------------------------------------------------------------------------
#pragma once

#include "LoadOrder.hpp"
#include "AudioFileLimits.hpp"

#include "SpeakerDiarizationEngine.hpp"

#include <NitroModules/Promise.hpp>
#include <NitroModules/HybridObject.hpp>
#include <HybridSpeakerDiarizationSpec.hpp>

#include <functional>
#include <memory>
#include <mutex>
#include <optional>

namespace margelo::nitro::onnx::speech {

class SpeakerDiarization : public HybridSpeakerDiarizationSpec {
 public:
  static constexpr auto TAG = "SpeakerDiarization";

  SpeakerDiarization();
  ~SpeakerDiarization() override;

  std::optional<std::function<void(double /* processedChunks */, double /* totalChunks */)>>
  getOnProgress() override;
  void setOnProgress(
      const std::optional<std::function<void(double /* processedChunks */, double /* totalChunks */)>>&
          onProgress) override;

  std::shared_ptr<Promise<void>> load(const SpeakerDiarizationConfig& config) override;
  bool isLoaded() override;
  double getSampleRate() override;
  std::shared_ptr<Promise<DiarizationResult>> process(
      const std::shared_ptr<ArrayBuffer>& samples) override;
  std::shared_ptr<Promise<DiarizationResult>> processFile(
      const std::string& path, const std::optional<AudioReadLimits>& limits) override;
  std::shared_ptr<Promise<void>> unload() override;

 private:
  SpeakerDiarizationEngine engine_;
  LoadOrder loadOrder_;
  // Guards onProgress_, which is set from the JS thread and read from the
  // inference thread inside the chunk callback.
  mutable std::mutex callbackMutex_;
  std::optional<std::function<void(double, double)>> onProgress_;
};

}  // namespace margelo::nitro::onnx::speech
