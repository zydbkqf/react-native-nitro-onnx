#pragma once

#include <memory>
#include <mutex>
#include <optional>

#include "HybridTextLanguageDetectorSpec.hpp"

namespace nitro::onnx::text {
class FasttextLidAdapter;
}

namespace margelo::nitro::onnx::text {

// Owns one fastText classifier. Detection is a single forward pass over an
// in-memory model, so the same lifecycle shape as the other objects applies
// while runs need no separate in-flight counter.
class NitroTextLanguageDetector final : public HybridTextLanguageDetectorSpec {
 public:
  NitroTextLanguageDetector();
  ~NitroTextLanguageDetector() override;

  std::shared_ptr<Promise<void>> load(const LanguageDetectorConfig& config) override;
  bool isLoaded() override;
  std::shared_ptr<Promise<LanguageDetectionResponse>> detect(const std::string& text,
                                                             const std::optional<DetectOptions>& options) override;
  std::shared_ptr<Promise<void>> unload() override;

 private:
  enum class State { Idle, Loading, Loaded, Unloading };

  void assertLoaded();

  mutable std::mutex mutex_;
  State state_ = State::Idle;
  std::unique_ptr<::nitro::onnx::text::FasttextLidAdapter> detector_;
  size_t minLength_ = 0;
};

}  // namespace margelo::nitro::onnx::text
