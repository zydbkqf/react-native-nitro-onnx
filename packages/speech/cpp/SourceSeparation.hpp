// ------------------------------------------------------------------------------
// SourceSeparation.hpp
// Nitro wrapper around SourceSeparationEngine.
// ------------------------------------------------------------------------------
#pragma once

#include "LoadOrder.hpp"

#include "SourceSeparationEngine.hpp"

#include <NitroModules/Promise.hpp>
#include <NitroModules/HybridObject.hpp>
#include <HybridSourceSeparationSpec.hpp>

#include <memory>
#include <string>
#include <vector>

namespace margelo::nitro::onnx::speech {

class SourceSeparation : public HybridSourceSeparationSpec {
 public:
  static constexpr auto TAG = "SourceSeparation";

  SourceSeparation();
  ~SourceSeparation() override;

  std::shared_ptr<Promise<void>> load(const SourceSeparationConfig& config) override;
  bool isLoaded() override;
  double getOutputSampleRate() override;
  double getNumStems() override;
  std::shared_ptr<Promise<SourceSeparationResult>> separate(
      const std::vector<std::shared_ptr<ArrayBuffer>>& channels, double sampleRate) override;
  std::shared_ptr<Promise<void>> unload() override;

 private:
  SourceSeparationEngine engine_;
  LoadOrder loadOrder_;
};

}  // namespace margelo::nitro::onnx::speech
