#include "NitroTabularSession.hpp"

#include <atomic>
#include <algorithm>
#include <chrono>
#include <cmath>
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

// Maps the public capacity tier onto the engine's static cap group; omitted
// defaults to the mid-tier (design §11.4).
engine::MemoryTier resolveEngineTier(const std::optional<MemoryTier>& tier) {
  if (!tier.has_value()) return engine::kDefaultTier;
  switch (*tier) {
    case MemoryTier::LOW: return engine::MemoryTier::Low;
    case MemoryTier::MID: return engine::MemoryTier::Mid;
    case MemoryTier::HIGH: return engine::MemoryTier::High;
  }
  return engine::kDefaultTier;
}

EvidenceState mapEvidenceState(::nitro_onnx::core::EpExecutionState state) {
  using S = ::nitro_onnx::core::EpExecutionState;
  switch (state) {
    case S::CpuOnly: return EvidenceState::CPU_ONLY;
    case S::EpOnly: return EvidenceState::EP_ONLY;
    case S::Mixed: return EvidenceState::MIXED;
    case S::Unsupported: return EvidenceState::UNSUPPORTED;
    case S::ExecutionFailed: return EvidenceState::EXECUTION_FAILED;
    case S::AssignmentNotVerified: return EvidenceState::OPERATOR_ASSIGNMENT_NOT_VERIFIED;
    case S::NotCollected: return EvidenceState::NOT_COLLECTED;
  }
  return EvidenceState::OPERATOR_ASSIGNMENT_NOT_VERIFIED;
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

// Fold pulled single rows into the columnar RawTable the engine consumes. The
// columnar bridge fills every missing source cell with monostate per row, so a
// column that first appears on a later row is aligned to its true row instead of
// shifting onto earlier rows.
engine::RawTable rowsToTable(const std::vector<StreamRow>& rows) {
  std::vector<engine::RawRow> rawRows;
  rawRows.reserve(rows.size());
  for (const auto& row : rows) {
    engine::RawRow raw;
    raw.reserve(row.size());
    for (const auto& [column, cell] : row) {
      raw.emplace(column, toEngineCell(cell));
    }
    rawRows.push_back(std::move(raw));
  }
  return engine::RawTable(rawRows);
}

// Pull one row on the worker thread. A resolved null means the source is
// exhausted; throws if the source rejects. Both Promise layers are awaited on
// this thread, so the session lock must NOT be held here.
bool pullStreamRow(const std::function<StreamRowPromise()>& nextRow, StreamRow& out) {
  StreamRowPromise outer = nextRow();
  auto inner = outer->await().get();
  StreamRowOrNull row = inner->await().get();
  if (std::get_if<nitro::NullType>(&row) != nullptr) return false;
  out = std::get<StreamRow>(std::move(row));
  return true;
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
       provider = config.provider, providerOptions = config.providerOptions,
       profilingPrefix = config.profilingFilePrefix,
       memoryTier = config.memoryTier,
       externalSchema = std::move(externalSchema)]() {
        try {
          auto loaded = ::nitro::onnx::tabular::platform::loadPackage(
              modelPath, base, provider, externalSchema, providerOptions, profilingPrefix);
          std::unique_lock lock(self->mutex_);
          self->engine_.attach(std::move(loaded.model), std::move(loaded.schema),
                               std::move(loaded.manifest), std::move(loaded.contract),
                               std::move(loaded.vocabs), std::move(loaded.tzProvider));
          self->engine_.setAdmissionTier(resolveEngineTier(memoryTier));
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

std::shared_ptr<Promise<std::vector<std::variant<ClassificationPrediction, RegressionPrediction, ForecastingPrediction>>>>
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
      Promise<std::vector<std::variant<ClassificationPrediction, RegressionPrediction, ForecastingPrediction>>>>(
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

        std::vector<std::variant<ClassificationPrediction, RegressionPrediction, ForecastingPrediction>> results;
        results.reserve(outcome.size());
        for (const auto& prediction : outcome) {
          if (prediction.classification) {
            ClassificationPrediction classification;
            classification.task = TabularTask::CLASSIFICATION;
            classification.label = prediction.label;
            classification.classIndex = static_cast<double>(prediction.classIndex);
            classification.probabilities = prediction.probabilities;
            results.emplace_back(std::move(classification));
          } else if (!prediction.forecastValues.empty()) {
            ForecastingPrediction forecasting;
            forecasting.task = TabularTask::FORECASTING;
            forecasting.values = prediction.forecastValues;
            forecasting.sequenceId = prediction.sequenceId;
            results.emplace_back(std::move(forecasting));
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

std::shared_ptr<Promise<std::vector<ForecastingPrediction>>>
NitroTabularSession::forecast(const BoundaryColumns& rows,
                              const std::optional<ForecastOptions>& options) {
  {
    std::unique_lock lock(mutex_);
    assertLoadedUnderLock();
  }

  const auto boundaryStart = std::chrono::steady_clock::now();
  const std::size_t rowCount = boundaryRowCount(rows);
  if (rowCount > engine::kMaxBatchRows) {
    throw ::nitro::onnx::tabular::TabularException(
        ::nitro::onnx::tabular::TabularErrorCode::BatchTooLarge,
        "forecast batch of " + std::to_string(rowCount) + " rows exceeds the limit");
  }
  const std::size_t incomingFuture =
      (options.has_value() && options->futureRows.has_value())
          ? boundaryRowCount(*options->futureRows) : 0;
  if (incomingFuture > engine::kMaxBatchRows) {
    throw ::nitro::onnx::tabular::TabularException(
        ::nitro::onnx::tabular::TabularErrorCode::BatchTooLarge,
        "futureRows of " + std::to_string(incomingFuture) + " rows exceeds the limit");
  }
  auto features = rowsFromSpec(rows);
  std::optional<engine::RawTable> futureRows;
  if (options.has_value() && options->futureRows.has_value()) {
    futureRows = rowsFromSpec(*options->futureRows);
  }
  const auto boundaryNanos =
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now() - boundaryStart)
          .count();

  state::admitRun(mutex_, state_, inFlight_);
  state::SyncRunGuard sync(inFlight_);

  return state::spawnAdmitted<Promise<std::vector<ForecastingPrediction>>>(
      sync, [self = std::dynamic_pointer_cast<NitroTabularSession>(shared_from_this()),
             features = std::move(features), futureRows = std::move(futureRows), boundaryNanos]() {
        RunGuard guard{self->inFlight_};
        std::vector<engine::Prediction> outcome;
        engine::StageNanos stage;
        engine::StageRssDelta rss;
        {
          std::unique_lock lock(self->mutex_);
          self->assertLoadedUnderLock();
          try {
            outcome = self->engine_.forecast(features, futureRows.has_value() ? &*futureRows : nullptr);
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

        std::vector<ForecastingPrediction> results;
        results.reserve(outcome.size());
        for (const auto& prediction : outcome) {
          if (prediction.forecastValues.empty()) {
            throw ::nitro::onnx::tabular::TabularException(
                ::nitro::onnx::tabular::TabularErrorCode::ModelContractMismatch,
                "forecast produced a non-forecasting prediction");
          }
          ForecastingPrediction forecasting;
          forecasting.task = TabularTask::FORECASTING;
          forecasting.values = prediction.forecastValues;
          forecasting.sequenceId = prediction.sequenceId;
          results.emplace_back(std::move(forecasting));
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

std::shared_ptr<Promise<std::vector<std::variant<ClassificationPrediction, RegressionPrediction, ForecastingPrediction>>>>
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
      Promise<std::vector<std::variant<ClassificationPrediction, RegressionPrediction, ForecastingPrediction>>>>(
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

        std::vector<std::variant<ClassificationPrediction, RegressionPrediction, ForecastingPrediction>> results;
        results.reserve(outcome.size());
        for (const auto& prediction : outcome) {
          if (prediction.classification) {
            ClassificationPrediction classification;
            classification.task = TabularTask::CLASSIFICATION;
            classification.label = prediction.label;
            classification.classIndex = static_cast<double>(prediction.classIndex);
            classification.probabilities = prediction.probabilities;
            results.emplace_back(std::move(classification));
          } else if (!prediction.forecastValues.empty()) {
            ForecastingPrediction forecasting;
            forecasting.task = TabularTask::FORECASTING;
            forecasting.values = prediction.forecastValues;
            forecasting.sequenceId = prediction.sequenceId;
            results.emplace_back(std::move(forecasting));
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

std::shared_ptr<Promise<void>> NitroTabularSession::runStream(
    const std::function<StreamRowPromise()>& nextRow,
    double chunkSize,
    const std::function<void(const std::vector<std::variant<ClassificationPrediction, RegressionPrediction, ForecastingPrediction>>&)>& onChunk) {
  state::admitRun(mutex_, state_, inFlight_);
  state::SyncRunGuard sync(inFlight_);

  return state::spawnAdmitted<Promise<void>>(
      sync, [self = std::dynamic_pointer_cast<NitroTabularSession>(shared_from_this()),
             nextRow, onChunk, chunkSize]() {
        RunGuard guard{self->inFlight_};
        if (!std::isfinite(chunkSize) || chunkSize < 1.0 ||
            std::trunc(chunkSize) != chunkSize) {
          throw ::nitro::onnx::tabular::TabularException(
              ::nitro::onnx::tabular::TabularErrorCode::ConfigInvalid,
              "runStream: chunkSize must be a positive integer");
        }
        const auto chunkLimit = static_cast<std::size_t>(chunkSize);
        if (chunkLimit > engine::kMaxBatchRows) {
          throw ::nitro::onnx::tabular::TabularException(
              ::nitro::onnx::tabular::TabularErrorCode::BatchTooLarge,
              "runStream: chunkSize exceeds the batch row limit");
        }

        std::vector<StreamRow> chunk;
        chunk.reserve(chunkLimit);

        while (true) {
          bool hasRow = false;
          {
            StreamRow row;
            hasRow = pullStreamRow(nextRow, row);
            if (hasRow) chunk.push_back(std::move(row));
          }
          if (hasRow && chunk.size() < chunkLimit) continue;

          if (chunk.empty()) break;

          engine::RawTable features = rowsToTable(chunk);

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

          std::vector<std::variant<ClassificationPrediction, RegressionPrediction, ForecastingPrediction>> results;
          results.reserve(outcome.size());
          for (const auto& prediction : outcome) {
            if (prediction.classification) {
              ClassificationPrediction classification;
              classification.task = TabularTask::CLASSIFICATION;
              classification.label = prediction.label;
              classification.classIndex = static_cast<double>(prediction.classIndex);
              classification.probabilities = prediction.probabilities;
              results.emplace_back(std::move(classification));
            } else if (!prediction.forecastValues.empty()) {
              ForecastingPrediction forecasting;
              forecasting.task = TabularTask::FORECASTING;
              forecasting.values = prediction.forecastValues;
              forecasting.sequenceId = prediction.sequenceId;
              results.emplace_back(std::move(forecasting));
            } else {
              RegressionPrediction regression;
              regression.task = TabularTask::REGRESSION;
              regression.value = prediction.value;
              results.emplace_back(std::move(regression));
            }
          }

          const auto toMs = [](std::int64_t n) { return static_cast<double>(n) / 1'000'000.0; };
          const auto toBytes = [](std::int64_t n) { return static_cast<double>(n); };
          const std::int64_t totalNanos = stage.feature + stage.tensor + stage.run;
          {
            std::unique_lock lock(self->mutex_);
            self->lastTiming_ = RunTiming(0.0, toMs(stage.feature), toMs(stage.tensor), toMs(stage.run),
                                          toMs(totalNanos), toBytes(rss.feature), toBytes(rss.tensor),
                                          toBytes(rss.run));
          }

          if (onChunk) onChunk(results);
          chunk.clear();
        }
      });
}

std::shared_ptr<Promise<void>> NitroTabularSession::resetStream() {
  std::unique_lock lock(mutex_);
  assertLoadedUnderLock();
  // A run (predict / processChunk / runStream) holds the in-flight slot for its
  // whole duration; clearing the cursor underneath it would leave that run
  // continuing from a cold state. Reject while a run is in flight, matching the
  // other run entry points.
  if (inFlight_.load() != 0) {
    throw ::nitro::onnx::tabular::TabularException(
        ::nitro::onnx::tabular::TabularErrorCode::RunInProgress,
        "another task is still running; reset the stream after it completes");
  }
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

VocabResidentEstimate NitroTabularSession::vocabResidentEstimate() {
  std::unique_lock lock(mutex_);
  if (!engine_.isLoaded()) {
    return VocabResidentEstimate(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
  }
  const auto est = engine_.vocabResident();
  return VocabResidentEstimate(
      static_cast<double>(est.entryCount),
      static_cast<double>(est.bucketCount),
      static_cast<double>(est.keyBytesActual),
      static_cast<double>(est.entryBytes),
      static_cast<double>(est.keyBytesEstimated),
      static_cast<double>(est.totalBytes));
}

StreamResidentEstimate NitroTabularSession::streamResidentEstimate() {
  std::unique_lock lock(mutex_);
  if (!engine_.isLoaded()) {
    return StreamResidentEstimate(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                                  0.0, 0.0);
  }
  const auto est = engine_.streamResident();
  return StreamResidentEstimate(
      static_cast<double>(est.featureCount),
      static_cast<double>(est.cumsumEntries),
      static_cast<double>(est.cumsumBuckets),
      static_cast<double>(est.rollingEntries),
      static_cast<double>(est.rollingBuckets),
      static_cast<double>(est.prefixEntries),
      static_cast<double>(est.prefixBuckets),
      static_cast<double>(est.rollingSamples),
      static_cast<double>(est.keyBytesActual),
      static_cast<double>(est.sequenceStreams),
      static_cast<double>(est.featureRowBytes),
      static_cast<double>(est.featureMapBytes),
      static_cast<double>(est.cumsumBytes),
      static_cast<double>(est.rollingBytes),
      static_cast<double>(est.prefixBytes),
      static_cast<double>(est.totalBytes));
}

std::vector<std::string> NitroTabularSession::activeProviders() {
  std::unique_lock lock(mutex_);
  if (!engine_.isLoaded()) {
    return {};
  }
  return engine_.activeProviders();
}

std::vector<ExecutionEvidence> NitroTabularSession::executionEvidence() {
  std::unique_lock lock(mutex_);
  if (!engine_.isLoaded()) {
    return {};
  }
  state::assertNoRunInFlight(inFlight_);
  const auto evidence = engine_.executionEvidence();
  std::vector<ExecutionEvidence> result;
  result.reserve(evidence.size());
  for (const auto& item : evidence) {
    result.emplace_back(item.provider, mapEvidenceState(item.state),
                         static_cast<double>(item.totalNodes),
                         static_cast<double>(item.attributedNodes), item.reason);
  }
  return result;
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
