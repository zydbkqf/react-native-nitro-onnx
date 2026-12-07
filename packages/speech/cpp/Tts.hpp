// ------------------------------------------------------------------------------
// TtsImpl.hpp
// ------------------------------------------------------------------------------
#pragma once

#include "LoadOrder.hpp"

#include "TtsEngine.hpp"

#include <NitroModules/Promise.hpp>
#include <NitroModules/HybridObject.hpp>
#include <HybridTtsSpec.hpp>

#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>

namespace margelo::nitro::onnx::speech {

class Tts : public HybridTtsSpec {
 public:
  static constexpr auto TAG = "Tts";

  Tts();
  ~Tts() override;

  std::optional<std::function<void(const TtsAudioChunk& /* chunk */)>> getOnAudioChunk() override;
  void setOnAudioChunk(
      const std::optional<std::function<void(const TtsAudioChunk& /* chunk */)>>& onAudioChunk) override;

  std::shared_ptr<Promise<void>> load(const TtsModelConfig& config) override;
  bool isLoaded() override;
  std::shared_ptr<Promise<TtsResult>> synthesize(
      const std::string& text,
      std::optional<double> speed,
      const std::optional<TtsReference>& reference,
      const std::optional<TtsGenerationOptions>& options) override;
  std::shared_ptr<Promise<TtsResult>> synthesizePhonemes(
      const std::vector<std::vector<double>>& phonemeCodepoints,
      std::optional<double> speed,
      const std::optional<TtsReference>& reference,
      const std::optional<TtsGenerationOptions>& options) override;
  std::shared_ptr<Promise<TtsResult>> synthesizeWithSpeaker(
      const std::string& text,
      const std::string& speakerId,
      std::optional<double> speed,
      const std::optional<std::string>& referenceText,
      const std::optional<TtsGenerationOptions>& options) override;
  std::shared_ptr<Promise<void>> saveWav(const TtsResult& result, const std::string& path) override;
  std::shared_ptr<Promise<void>> unload() override;

 private:
  TtsEngine engine_;
  LoadOrder loadOrder_;
  // Guards onAudioChunk_, which is set from the JS thread and read from the
  // inference thread inside the generation callback.
  mutable std::mutex callbackMutex_;
  std::optional<std::function<void(const TtsAudioChunk&)>> onAudioChunk_;
};

}  // namespace margelo::nitro::onnx::speech
