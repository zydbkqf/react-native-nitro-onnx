#include "NitroTabularSession.hpp"

#include <atomic>
#include <algorithm>
#include <chrono>
#include <exception>
#include <utility>

#include <NitroModules/Promise.hpp>

#include "TabularErrors.hpp"
#include "engine/batch_limit.hpp"
#include "platform/absolute_file.hpp"
#include "platform/package_loader.hpp"
#include "platform/process_memory.hpp"

namespace margelo::nitro::onnx::tabular {

namespace {

namespace engine = ::nitro::onnx::tabular::engine;
namespace state = ::nitro::onnx::tabular;
namespace package = ::nitro::onnx::tabular::package;
namespace platform = ::nitro::onnx::tabular::platform;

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

// Columnar boundary payload: source column -> cell vector across rows. The
// session materializes the engine's RawTable directly; no per-row RawRow map
// survives on this path.
using BoundaryColumns =
    std::unordered_map<std::string, std::vector<std::variant<nitro::NullType, bool, std::string, double>>>;

std::size_t boundaryRowCount(const BoundaryColumns& rows) {
  std::size_t rowCount = 0;
  for (const auto& [column, cells] : rows) {
    rowCount = std::max(rowCount, cells.size());
  }
  return rowCount;
}

engine::RawTable rowsFromSpec(const BoundaryColumns& rows) {
  const std::size_t rowCount = boundaryRowCount(rows);
  engine::RawTable out;
  out.rowCount = rowCount;
  for (const auto& [column, cells] : rows) {
    std::vector<engine::CellValue> vec;
    vec.reserve(rowCount);
    for (std::size_t i = 0; i < rowCount; ++i) {
      vec.push_back(i < cells.size() ? toEngineCell(cells[i]) : engine::CellValue(std::monostate{}));
    }
    out.columns.emplace(column, std::move(vec));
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

  // Resolve the external schema source up front: `path` and `bytes` are mutually
  // exclusive. The resolved bytes are handed to the assembler, which still gates
  // them against the manifest's recorded schemaSha256 (verified copy, not override).
  std::optional<package::ExternalSchema> externalSchema;
  if (config.schemaSource.has_value()) {
    const auto& source = *config.schemaSource;
    const bool hasPath = source.path.has_value();
    const bool hasBytes = source.bytes.has_value();
    if (hasPath && hasBytes) {
      throw ::nitro::onnx::tabular::TabularException(
          ::nitro::onnx::tabular::TabularErrorCode::ConfigInvalid,
          "schemaSource: path and bytes are mutually exclusive");
    }
    if (!hasPath && !hasBytes) {
      throw ::nitro::onnx::tabular::TabularException(
          ::nitro::onnx::tabular::TabularErrorCode::ConfigInvalid,
          "schemaSource: either path or bytes is required");
    }
    if (hasBytes) {
      const auto& buffer = *source.bytes;
      const char* data = reinterpret_cast<const char*>(buffer->data());
      externalSchema = package::ExternalSchema{std::string(data, buffer->size())};
    } else {
      externalSchema = package::ExternalSchema{
          platform::readAbsoluteFile(source.path->path, "schemaSource")};
    }
  }

  auto task = Promise<void>::async(
      [self = std::dynamic_pointer_cast<NitroTabularSession>(shared_from_this()),
       modelPath = config.modelPackage.path, base = baseName(config.modelPackage.base),
       provider = config.provider, externalSchema = std::move(externalSchema)]() {
        try {
          auto loaded = ::nitro::onnx::tabular::platform::loadPackage(
              modelPath, base, provider, externalSchema);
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
    const BoundaryColumns& rows,
    const std::optional<PredictOptions>& options) {
  {
    std::unique_lock lock(mutex_);
    assertLoadedUnderLock();
  }

  const auto boundaryStart = std::chrono::steady_clock::now();
  // Lightweight row guard before the rows are materialized into the RawTable;
  // the engine repeats the combined rows + history admission as a fail-closed
  // backstop.
  const std::size_t rowCount = boundaryRowCount(rows);
  if (rowCount > engine::kMaxBatchRows) {
    throw ::nitro::onnx::tabular::TabularException(
        ::nitro::onnx::tabular::TabularErrorCode::BatchTooLarge,
        "predict batch of " + std::to_string(rowCount) + " rows exceeds the limit");
  }
  const std::size_t incomingHistory =
      (options.has_value() && options->history.has_value())
          ? boundaryRowCount(*options->history) : 0;
  if (incomingHistory > engine::kMaxHistoryRows) {
    throw ::nitro::onnx::tabular::TabularException(
        ::nitro::onnx::tabular::TabularErrorCode::BatchTooLarge,
        "history of " + std::to_string(incomingHistory) + " rows exceeds the limit");
  }
  auto features = rowsFromSpec(rows);
  std::optional<engine::RawTable> history;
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
    const BoundaryColumns& rows) {
  {
    std::unique_lock lock(mutex_);
    assertLoadedUnderLock();
  }

  const auto boundaryStart = std::chrono::steady_clock::now();
  const std::size_t rowCount = boundaryRowCount(rows);
  if (rowCount > engine::kMaxBatchRows) {
    throw ::nitro::onnx::tabular::TabularException(
        ::nitro::onnx::tabular::TabularErrorCode::BatchTooLarge,
        "streaming chunk of " + std::to_string(rowCount) + " rows exceeds the limit");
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
