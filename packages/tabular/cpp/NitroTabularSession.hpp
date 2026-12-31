#pragma once

#include <atomic>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

#include "HybridTabularSessionSpec.hpp"

#include "engine/tabular_engine.hpp"
#include "state/TabularLoadState.hpp"

namespace margelo::nitro::onnx::tabular {

// One row pulled by the streaming source. `NullType` is the exhausted signal.
using StreamRowCell = std::variant<nitro::NullType, bool, std::string, double>;
using StreamRow = std::unordered_map<std::string, StreamRowCell>;
using StreamRowOrNull = std::variant<nitro::NullType, StreamRow>;
// Double-wrapped Promise: the outer AsyncJSCallback result resolves to the JS
// Promise the source returned, which itself resolves to the row (or null).
using StreamRowPromise =
    std::shared_ptr<Promise<std::shared_ptr<Promise<StreamRowOrNull>>>>;

// One loaded model package. State machine per design §9.2; the engine behind it
// is state-free and only called once loaded. The platform assembly (resource
// resolution, manifest/schema load, core session construction) lives in the
// platform layer and is handed to `attachEngine` by the load path.
class NitroTabularSession final : public HybridTabularSessionSpec {
 public:
  NitroTabularSession();
  ~NitroTabularSession() override;

  std::shared_ptr<Promise<void>> load(const TabularConfig& config) override;
  std::shared_ptr<Promise<std::vector<std::variant<ClassificationPrediction, RegressionPrediction, ForecastingPrediction>>>>
  predict(const std::unordered_map<std::string, std::vector<std::variant<nitro::NullType, bool, std::string, double>>>& rows,
          const std::optional<PredictOptions>& options) override;
  std::shared_ptr<Promise<std::vector<ForecastingPrediction>>> forecast(
      const std::unordered_map<std::string, std::vector<std::variant<nitro::NullType, bool, std::string, double>>>& rows,
      const std::optional<ForecastOptions>& options) override;
  std::shared_ptr<Promise<std::vector<std::variant<ClassificationPrediction, RegressionPrediction, ForecastingPrediction>>>>
  processChunk(const std::unordered_map<std::string, std::vector<std::variant<nitro::NullType, bool, std::string, double>>>& rows) override;
  std::shared_ptr<Promise<void>> runStream(
      const std::function<StreamRowPromise()>& nextRow,
      double chunkSize,
      const std::function<void(const std::vector<std::variant<ClassificationPrediction, RegressionPrediction, ForecastingPrediction>>&)>& onChunk) override;
  std::shared_ptr<Promise<void>> resetStream() override;
  std::shared_ptr<Promise<void>> unload() override;
  std::variant<nitro::NullType, RunTiming> lastRunTiming() override;
  ProcessMemoryInfo processMemory() override;
  VocabResidentEstimate vocabResidentEstimate() override;
  StreamResidentEstimate streamResidentEstimate() override;
  std::vector<std::string> activeProviders() override;
  std::vector<ExecutionEvidence> executionEvidence() override;

 private:
  void assertLoadedUnderLock();

  mutable std::mutex mutex_;
  ::nitro::onnx::tabular::TabularLoadState state_ =
      ::nitro::onnx::tabular::TabularLoadState::Created;
  std::atomic<int> inFlight_{0};
  ::nitro::onnx::tabular::engine::TabularEngine engine_;
  std::optional<RunTiming> lastTiming_;
};

}  // namespace margelo::nitro::onnx::tabular
