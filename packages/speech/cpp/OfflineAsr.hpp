// ------------------------------------------------------------------------------
// OfflineAsr.hpp
// ------------------------------------------------------------------------------
#pragma once

#include "LoadOrder.hpp"
#include "AudioFileLimits.hpp"

#include "AsrEngine.hpp"

#include <NitroModules/Promise.hpp>
#include <NitroModules/HybridObject.hpp>
#include <HybridOfflineAsrSpec.hpp>

#include <memory>

namespace margelo::nitro::onnx::speech {

class OfflineAsr : public HybridOfflineAsrSpec {
 public:
  static constexpr auto TAG = "OfflineAsr";

  OfflineAsr();
  ~OfflineAsr() override;

  std::shared_ptr<Promise<void>> load(const AsrModelConfig& config) override;
  bool isLoaded() override;
  std::shared_ptr<Promise<AsrResult>> recognize(const std::shared_ptr<ArrayBuffer>& samples) override;
  std::shared_ptr<Promise<AsrResult>> recognizeFile(const std::string& path,
                                                    const std::optional<AudioReadLimits>& limits) override;
  std::shared_ptr<Promise<std::vector<AsrResult>>> recognizeBatch(
      const std::vector<std::shared_ptr<ArrayBuffer>>& samples,
      const std::optional<std::string>& hotwords) override;
  std::shared_ptr<Promise<AsrResult>> recognizeWithHotwords(
      const std::shared_ptr<ArrayBuffer>& samples, const std::string& hotwords) override;
  std::shared_ptr<Promise<void>> unload() override;

 private:
  OfflineAsrEngine engine_;
  LoadOrder loadOrder_;
};

}  // namespace margelo::nitro::onnx::speech
