// ------------------------------------------------------------------------------
// ForcedAligner.hpp
// Nitro hybrid object for word-level forced alignment.
// ------------------------------------------------------------------------------
#pragma once

#include "LoadOrder.hpp"
#include "AudioFileLimits.hpp"

#include "ForcedAlignerEngine.hpp"

#include <NitroModules/HybridObject.hpp>
#include <NitroModules/Promise.hpp>
#include <HybridForcedAlignerSpec.hpp>

namespace margelo::nitro::onnx::speech {

class ForcedAligner : public HybridForcedAlignerSpec {
 public:
  static constexpr auto TAG = "ForcedAligner";

  ForcedAligner();
  ~ForcedAligner() override;

  std::shared_ptr<Promise<void>> load(const ForcedAlignerConfig& config) override;
  bool isLoaded() override;
  double getSampleRate() override;
  std::shared_ptr<Promise<ForcedAlignmentResult>> align(
      const std::shared_ptr<ArrayBuffer>& samples, const std::string& text) override;
  std::shared_ptr<Promise<ForcedAlignmentResult>> alignFile(
      const std::string& path, const std::string& text,
      const std::optional<AudioReadLimits>& limits) override;
  std::shared_ptr<Promise<void>> unload() override;

 private:
  ForcedAlignerEngine engine_;
  LoadOrder loadOrder_;
};

}  // namespace margelo::nitro::onnx::speech
