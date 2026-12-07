// ------------------------------------------------------------------------------
// StreamingAsr.hpp
// ------------------------------------------------------------------------------
#pragma once

#include "LoadOrder.hpp"

#include "AsrEngine.hpp"

#include <NitroModules/Promise.hpp>
#include <NitroModules/HybridObject.hpp>
#include <HybridStreamingAsrSpec.hpp>

#include <functional>
#include <memory>
#include <mutex>
#include <optional>

namespace margelo::nitro::onnx::speech {

class StreamingAsr : public HybridStreamingAsrSpec,
                         public StreamingAsrListener {
 public:
  static constexpr auto TAG = "StreamingAsr";

  StreamingAsr();
  ~StreamingAsr() override;

  std::shared_ptr<Promise<void>> load(const AsrModelConfig& config) override;
  bool isLoaded() override;
  std::shared_ptr<Promise<void>> acceptWaveform(const std::shared_ptr<ArrayBuffer>& samples) override;
  std::shared_ptr<Promise<AsrResult>> finalize() override;
  std::shared_ptr<Promise<void>> setHotwords(const std::string& hotwords) override;
  std::shared_ptr<Promise<void>> reset() override;
  std::shared_ptr<Promise<void>> unload() override;

  // Nitro event callback getters/setters.
  std::optional<std::function<void(const AsrResult& /* result */)>> getOnPartialResult() override;
  void setOnPartialResult(
      const std::optional<std::function<void(const AsrResult& /* result */)>>& onPartialResult) override;
  std::optional<std::function<void(const AsrResult& /* result */)>> getOnFinalResult() override;
  void setOnFinalResult(
      const std::optional<std::function<void(const AsrResult& /* result */)>>& onFinalResult) override;
  std::optional<std::function<void(const std::string& /* error */)>> getOnError() override;
  void setOnError(
      const std::optional<std::function<void(const std::string& /* error */)>>& onError) override;

  void onPartialResult(const AsrEngineResult& result) override;
  void onFinalResult(const AsrEngineResult& result) override;
  void onError(const std::string& error) override;

 private:
  StreamingAsrEngine engine_;
  LoadOrder loadOrder_;
  // Nitro sets these callbacks from the JS thread while the engine worker reads
  // them; the mutex keeps the std::optional<std::function> itself safe to touch.
  mutable std::mutex callbackMutex_;
  std::optional<std::function<void(const AsrResult&)>> onPartialResult_;
  std::optional<std::function<void(const AsrResult&)>> onFinalResult_;
  std::optional<std::function<void(const std::string&)>> onError_;
};

}  // namespace margelo::nitro::onnx::speech
