// ------------------------------------------------------------------------------
// StreamingDiarization.hpp
// Nitro hybrid object for streaming speaker diarization.
// ------------------------------------------------------------------------------
#pragma once

#include "LoadOrder.hpp"

#include "StreamingDiarizationEngine.hpp"

#include <NitroModules/HybridObject.hpp>
#include <NitroModules/Promise.hpp>
#include <HybridStreamingDiarizationSpec.hpp>

namespace margelo::nitro::onnx::speech {

class StreamingDiarization : public HybridStreamingDiarizationSpec {
 public:
  static constexpr auto TAG = "StreamingDiarization";

  StreamingDiarization();
  ~StreamingDiarization() override;

  std::shared_ptr<Promise<void>> load(const StreamingDiarizationConfig& config) override;
  bool isLoaded() override;
  double getSampleRate() override;
  std::shared_ptr<Promise<std::vector<StreamingDiarizationSegment>>> acceptWaveform(
      const std::shared_ptr<ArrayBuffer>& samples) override;
  std::shared_ptr<Promise<std::vector<StreamingDiarizationSegment>>> flush() override;
  double getSpeakerCount() override;
  std::shared_ptr<Promise<void>> reset() override;
  std::shared_ptr<Promise<void>> unload() override;

 private:
  StreamingDiarizationEngine engine_;
  LoadOrder loadOrder_;
};

}  // namespace margelo::nitro::onnx::speech
