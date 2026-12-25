#include "NitroTabularSession.hpp"

#include <atomic>
#include <chrono>
#include <exception>
#include <utility>

#include <NitroModules/Promise.hpp>

#include "TabularErrors.hpp"
#include "engine/batch_limit.hpp"
#include "platform/package_loader.hpp"
#include "platform/process_memory.hpp"

namespace margelo::nitro::onnx::tabular {

namespace {

namespace engine = ::nitro::onnx::tabular::engine;
namespace state = ::nitro::onnx::tabular;

// Worker-side reservation: the outer SyncRunGuard hands the in-flight slot to
// the async task; this guard releases it when the task finishes, whether it
// returns normally or throws.
struct RunGuard {
  std::atomic<int>& counter;
  ~RunGuard() { counter.fetch_sub(1); }
};

std::string baseName(ModelPathBase base) {
  switch (base) {
    case ModelPathBase::RESOURCE: return "resource";
    case ModelPathBase::BUNDLE: return "bundle";
    case ModelPathBase::ASSET: return "asset";
    case ModelPathBase::ABSOLUTE: return "absolute";
  }
  return "absolute";
}

// Maps the boundary Nitro cell variant onto the engine-layer CellValue. The
// engine parses / classifies the cell (null / number / string / boolean) rather
// than the Nitro layer pre-stripping it to a double.
engine::CellValue toEngineCell(
    const std::variant<nitro::NullType, bool, std::string, double>& cell) {
  if (const auto* number = std::get_if<double>(&cell)) {
    return engine::CellValue(*number);
  }
  if (const auto* text = std::get_if<std::string>(&cell)) {
    return engine::CellValue(*text);
  }
  if (const auto* flag = std::get_if<bool>(&cell)) {
    return engine::CellValue(*flag);
  }
  return engine::CellValue(std::monostate{});
}

std::vector<engine::RawRow> rowsFromSpec(
    const std::vector<std::unordered_map<std::string, std::variant<nitro::NullType, bool, std::string, double>>>& rows) {
  std::vector<engine::RawRow> out;
  out.reserve(rows.size());
  for (const auto& row : rows) {
    engine::RawRow rawRow;
    for (const auto& [key, cell] : row) {
      rawRow.emplace(key, toEngineCell(cell));
    }
    out.push_back(std::move(rawRow));
  }
  return out;
}

}  // namespace

NitroTabularSession::NitroTabularSession() : HybridObject(TAG) {}
NitroTabularSession::~NitroTabularSession() = default;

void NitroTabularSession::assertLoadedUnderLock() {
  switch (state_) {
    case state::TabularLoadState::Loaded: return;
    case state::TabularLoadState::Loading:
      throw ::nitro::onnx::tabular::TabularException(
          ::nitro::onnx::tabular::TabularErrorCode::LoadInProgress, "a load is still in progress");
    default:
      throw ::nitro::onnx::tabular::TabularException(
          ::nitro::onnx::tabular::TabularErrorCode::NotLoaded, "load() has not completed");
  }
}

std::shared_ptr<Promise<void>> NitroTabularSession::load(const TabularConfig& config) {
  state::LoadClaim claim(mutex_, state_);

  const std::string schemaSourcePath =
      config.schemaSource.has_value() ? config.schemaSource->path.path : std::string();

  auto task = Promise<void>::async(
      [self = std::dynamic_pointer_cast<NitroTabularSession>(shared_from_this()),
       modelPath = config.modelPackage.path, base = baseName(config.modelPackage.base),
       provider = config.provider, schemaSourcePath]() {
        try {
          auto loaded = ::nitro::onnx::tabular::platform::loadPackage(
              modelPath, base, provider, schemaSourcePath);
          std::unique_lock lock(self->mutex_);
          self->engine_.attach(std::move(loaded.model), std::move(loaded.schema),
                               std::move(loaded.manifest), std::move(loaded.contract),
                               std::move(loaded.vocabs), std::move(loaded.tzProvider));
          self->state_ = state::TabularLoadState::Loaded;
        } catch (...) {
          // No resource was attached on this path; the failed load can return to
          // Created for a retry (§9.2). A staged load that held resources would
          // stay Failed until its cleanup finished.
          std::unique_lock lock(self->mutex_);
          self->engine_.unload();
          self->state_ = state::TabularLoadState::Created;
          throw;
        }
      });
  claim.release();
  return task;
}

std::shared_ptr<Promise<std::vector<std::variant<ClassificationPrediction, RegressionPrediction>>>>
NitroTabularSession::predict(
    const std::vector<std::unordered_map<std::string, std::variant<nitro::NullType, bool, std::string, double>>>& rows,
    const std::optional<PredictOptions>& options) {
  {
    std::unique_lock lock(mutex_);
    assertLoadedUnderLock();
  }

  const auto boundaryStart = std::chrono::steady_clock::now();
  // Lightweight row guard before the rows are materialized into RawRow maps;
  // the engine repeats the combined rows + history admission as a fail-closed
  // backstop.
  if (rows.size() > engine::kMaxBatchRows) {
    throw ::nitro::onnx::tabular::TabularException(
        ::nitro::onnx::tabular::TabularErrorCode::BatchTooLarge,
        "predict batch of " + std::to_string(rows.size()) + " rows exceeds the limit");
  }
  const std::size_t incomingHistory =
      (options.has_value() && options->history.has_value()) ? options->history->size() : 0;
  if (incomingHistory > engine::kMaxHistoryRows) {
    throw ::nitro::onnx::tabular::TabularException(
        ::nitro::onnx::tabular::TabularErrorCode::BatchTooLarge,
        "history of " + std::to_string(incomingHistory) + " rows exceeds the limit");
  }
  auto features = rowsFromSpec(rows);
  std::optional<std::vector<engine::RawRow>> history;
  if (options.has_value() && options->history.has_value()) {
    history = rowsFromSpec(*options->history);
  }
  const auto boundaryNanos =
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now() - boundaryStart)
          .count();

  state::admitRun(mutex_, state_, inFlight_);
  state::SyncRunGuard sync(inFlight_);

  return state::spawnAdmitted<
      Promise<std::vector<std::variant<ClassificationPrediction, RegressionPrediction>>>>(
      sync, [self = std::dynamic_pointer_cast<NitroTabularSession>(shared_from_this()),
             features = std::move(features), history = std::move(history), boundaryNanos]() {
        RunGuard guard{self->inFlight_};
        std::vector<engine::Prediction> outcome;
        engine::StageNanos stage;
        engine::StageRssDelta rss;
        {
          std::unique_lock lock(self->mutex_);
          self->assertLoadedUnderLock();
          try {
            outcome = self->engine_.predict(features, history.has_value() ? &*history : nullptr);
          } catch (const ::nitro::onnx::tabular::TabularException& e) {
            if (::nitro::onnx::tabular::isBatchValidationCause(e.code())) {
              throw ::nitro::onnx::tabular::TabularException(
                  ::nitro::onnx::tabular::TabularErrorCode::BatchValidationFailed,
                  ::nitro::onnx::tabular::batchValidationEnvelope(e.code(), e.context(), e.detail()),
                  e.context());
            }
            throw;
          }
          stage = self->engine_.lastStageTiming();
          rss = self->engine_.lastRssDelta();
        }

        std::vector<std::variant<ClassificationPrediction, RegressionPrediction>> results;
        results.reserve(outcome.size());
        for (const auto& prediction : outcome) {
          if (prediction.classification) {
            ClassificationPrediction classification;
            classification.task = TabularTask::CLASSIFICATION;
            classification.label = prediction.label;
            classification.classIndex = static_cast<double>(prediction.classIndex);
            classification.probabilities = prediction.probabilities;
            results.emplace_back(std::move(classification));
          } else {
            RegressionPrediction regression;
            regression.task = TabularTask::REGRESSION;
            regression.value = prediction.value;
            results.emplace_back(std::move(regression));
          }
        }

        const auto toMs = [](std::int64_t nanos) {
          return static_cast<double>(nanos) / 1'000'000.0;
        };
        const auto toBytes = [](std::int64_t bytes) {
          return static_cast<double>(bytes);
        };
        const std::int64_t totalNanos = boundaryNanos + stage.feature + stage.tensor + stage.run;
        {
          std::unique_lock lock(self->mutex_);
          self->lastTiming_ = RunTiming(toMs(boundaryNanos), toMs(stage.feature),
                                         toMs(stage.tensor), toMs(stage.run), toMs(totalNanos),
                                         toBytes(rss.feature), toBytes(rss.tensor), toBytes(rss.run));
        }
        return results;
      });
}

std::shared_ptr<Promise<std::vector<std::variant<ClassificationPrediction, RegressionPrediction>>>>
NitroTabularSession::processChunk(
    const std::vector<std::unordered_map<std::string, std::variant<nitro::NullType, bool, std::string, double>>>& rows) {
  {
    std::unique_lock lock(mutex_);
    assertLoadedUnderLock();
  }

  const auto boundaryStart = std::chrono::steady_clock::now();
  if (rows.size() > engine::kMaxBatchRows) {
    throw ::nitro::onnx::tabular::TabularException(
        ::nitro::onnx::tabular::TabularErrorCode::BatchTooLarge,
        "streaming chunk of " + std::to_string(rows.size()) + " rows exceeds the limit");
  }
  auto features = rowsFromSpec(rows);
  const auto boundaryNanos =
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now() - boundaryStart)
          .count();

  state::admitRun(mutex_, state_, inFlight_);
  state::SyncRunGuard sync(inFlight_);

  return state::spawnAdmitted<
      Promise<std::vector<std::variant<ClassificationPrediction, RegressionPrediction>>>>(
      sync, [self = std::dynamic_pointer_cast<NitroTabularSession>(shared_from_this()),
             features = std::move(features), boundaryNanos]() {
        RunGuard guard{self->inFlight_};
        std::vector<engine::Prediction> outcome;
        engine::StageNanos stage;
        engine::StageRssDelta rss;
        {
          std::unique_lock lock(self->mutex_);
          self->assertLoadedUnderLock();
          try {
            outcome = self->engine_.processChunk(features);
          } catch (const ::nitro::onnx::tabular::TabularException& e) {
            if (::nitro::onnx::tabular::isBatchValidationCause(e.code())) {
              throw ::nitro::onnx::tabular::TabularException(
                  ::nitro::onnx::tabular::TabularErrorCode::BatchValidationFailed,
                  ::nitro::onnx::tabular::batchValidationEnvelope(e.code(), e.context(), e.detail()),
                  e.context());
            }
            throw;
          }
          stage = self->engine_.lastStageTiming();
          rss = self->engine_.lastRssDelta();
        }

        std::vector<std::variant<ClassificationPrediction, RegressionPrediction>> results;
        results.reserve(outcome.size());
        for (const auto& prediction : outcome) {
          if (prediction.classification) {
            ClassificationPrediction classification;
            classification.task = TabularTask::CLASSIFICATION;
            classification.label = prediction.label;
            classification.classIndex = static_cast<double>(prediction.classIndex);
            classification.probabilities = prediction.probabilities;
            results.emplace_back(std::move(classification));
          } else {
            RegressionPrediction regression;
            regression.task = TabularTask::REGRESSION;
            regression.value = prediction.value;
            results.emplace_back(std::move(regression));
          }
        }

        const auto toMs = [](std::int64_t nanos) {
          return static_cast<double>(nanos) / 1'000'000.0;
        };
        const auto toBytes = [](std::int64_t bytes) {
          return static_cast<double>(bytes);
        };
        const std::int64_t totalNanos = boundaryNanos + stage.feature + stage.tensor + stage.run;
        {
          std::unique_lock lock(self->mutex_);
          self->lastTiming_ = RunTiming(toMs(boundaryNanos), toMs(stage.feature),
                                         toMs(stage.tensor), toMs(stage.run), toMs(totalNanos),
                                         toBytes(rss.feature), toBytes(rss.tensor), toBytes(rss.run));
        }
        return results;
      });
}

std::shared_ptr<Promise<void>> NitroTabularSession::resetStream() {
  std::unique_lock lock(mutex_);
  assertLoadedUnderLock();
  engine_.resetStream();
  return Promise<void>::async([]() {});
}

std::variant<nitro::NullType, RunTiming> NitroTabularSession::lastRunTiming() {
  std::unique_lock lock(mutex_);
  if (!lastTiming_.has_value()) {
    return nitro::NullType{};
  }
  return *lastTiming_;
}

ProcessMemoryInfo NitroTabularSession::processMemory() {
  const auto memory = ::nitro::onnx::tabular::platform::readProcessMemory();
  return ProcessMemoryInfo(
      static_cast<double>(memory.rssBytes),
      std::string(memory.source),
      memory.available);
}

std::vector<std::string> NitroTabularSession::activeProviders() {
  std::unique_lock lock(mutex_);
  if (!engine_.isLoaded()) {
    return {};
  }
  return engine_.activeProviders();
}

std::shared_ptr<Promise<void>> NitroTabularSession::unload() {
  if (!state::beginUnload(mutex_, state_, inFlight_)) {
    return Promise<void>::async([]() {});
  }

  // Own the Unloading transition: if the async task cannot be created (a sync
  // throw before the body runs), the claim reverts to Loaded instead of leaving
  // the session stuck in Unloading.
  state::UnloadClaim claim(mutex_, state_);
  auto task = Promise<void>::async(
      [self = std::dynamic_pointer_cast<NitroTabularSession>(shared_from_this())]() {
        try {
          std::unique_lock lock(self->mutex_);
          self->engine_.unload();
        } catch (...) {
          // Still settle out of Unloading even if cleanup threw, then rethrow so
          // the promise rejects; the session must not remain Unloading.
          state::finishUnload(self->mutex_, self->state_);
          throw;
        }
        state::finishUnload(self->mutex_, self->state_);
      });
  claim.release();
  return task;
}

}  // namespace margelo::nitro::onnx::tabular
