#include "engine/tabular_engine.hpp"

#include <chrono>
#include <limits>
#include <variant>

#include "TabularErrors.hpp"
#include "engine/batch_limit.hpp"
#include "engine/error_mapping.hpp"
#include "engine/feature_engine.hpp"
#include "nitro_onnx/core/native_result.hpp"
#include "platform/process_memory.hpp"

namespace nitro::onnx::tabular::engine {

namespace core = ::nitro_onnx::core;

void TabularEngine::attach(LoadedModelSession model, schema::TabularSchema schema,
                           schema::Manifest manifest, ResolvedContract contract,
                           std::unordered_map<std::string, engine::VocabLookup> vocabs,
                           std::shared_ptr<engine::ITimezoneProvider> tzProvider) {
  model_ = std::move(model);
  schema_ = std::move(schema);
  manifest_ = std::move(manifest);
  contract_ = std::move(contract);
  vocabs_ = std::move(vocabs);
  tzProvider_ = std::move(tzProvider);
}

void TabularEngine::unload() {
  model_.session.reset();
  // Release the session-private staged directory now, not at engine destruction
  // (§5.3: the cache is cleaned on unload, not on process teardown).
  model_.materializedDir.reset();
  model_.metadata = {};
}

std::vector<std::string> TabularEngine::activeProviders() const {
  if (!model_.session) {
    return {};
  }
  return model_.session->activeProviders();
}

std::vector<Prediction> TabularEngine::predict(const std::vector<RawRow>& rows,
                                               const std::vector<RawRow>* history) const {
  if (!model_.session) {
    throw TabularException(TabularErrorCode::NotLoaded, "engine has no loaded session");
  }
  if (rows.empty()) {
    throw TabularException(TabularErrorCode::BatchEmpty, "predict received an empty batch");
  }
  if (!contract_.dynamicBatch && rows.size() != contract_.fixedBatch) {
    throw TabularException(TabularErrorCode::ModelContractMismatch,
                           "predict batch of " + std::to_string(rows.size()) +
                               " rows does not match the static batch of " +
                               std::to_string(contract_.fixedBatch));
  }
  if (!batchWithinLimit(rows.size())) {
    throw TabularException(TabularErrorCode::BatchTooLarge,
                           "predict batch of " + std::to_string(rows.size()) +
                               " rows exceeds the limit of " +
                               std::to_string(kMaxBatchRows));
  }

  // History rows are prepended to the combined candidate matrix, so the row
  // safeguard and feature-matrix budget cover rows + history together; the
  // input tensor and result vectors still cover the predict rows only.
  const std::size_t historySize = history ? history->size() : 0;
  if (historySize > kMaxHistoryRows) {
    throw TabularException(TabularErrorCode::BatchTooLarge,
                           "history of " + std::to_string(historySize) +
                               " rows exceeds the limit of " +
                               std::to_string(kMaxHistoryRows));
  }
  if (rows.size() > std::numeric_limits<std::size_t>::max() - historySize) {
    throw TabularException(TabularErrorCode::BatchTooLarge,
                           "rows + history row count overflows");
  }
  const std::size_t combinedRows = rows.size() + historySize;
  if (!batchWithinLimit(combinedRows)) {
    throw TabularException(TabularErrorCode::BatchTooLarge,
                           "combined batch (rows + history) of " +
                               std::to_string(combinedRows) +
                               " rows exceeds the limit of " +
                               std::to_string(kMaxBatchRows));
  }
  if (!batchWithinBudget(rows.size(), schema_, nullptr)) {
    throw TabularException(TabularErrorCode::BatchTooLarge,
                           "input batch exceeds the placeholder total input-size limit");
  }

  // RSS snapshots are taken outside the timed stage boundaries so the reading
  // itself does not inflate the stage wall-clock delta.
  const auto memBeforeFeature = platform::readProcessMemory();
  const auto featureStart = std::chrono::steady_clock::now();
  const FeatureEngine features(schema_, vocabs_,
                               tzProvider_ ? tzProvider_.get() : nullptr,
                               manifest_.usesFutureRows);
  const FeatureMatrix featureRows = features.compute(rows, history);
  const auto tensorStart = std::chrono::steady_clock::now();
  const auto memAfterFeature = platform::readProcessMemory();

  std::vector<std::vector<std::uint8_t>> scratch;
  auto views = buildInputs(schema_, featureRows, scratch);
  const auto runStart = std::chrono::steady_clock::now();
  const auto memAfterTensor = platform::readProcessMemory();

  const auto result = model_.session->run(contract_.inputNames, views, {contract_.outputName});
  const auto runEnd = std::chrono::steady_clock::now();
  const auto memAfterRun = platform::readProcessMemory();
  if (const auto* error = std::get_if<core::NativeError>(&result)) {
    throw TabularException(tabularCodeForCoreError(error->code, ErrorStage::Run), error->message);
  }

  const auto& tensors = std::get<std::vector<core::Tensor>>(result);
  if (tensors.empty()) {
    throw TabularException(TabularErrorCode::ModelContractMismatch, "model returned no output");
  }

  lastStage_.feature = std::chrono::duration_cast<std::chrono::nanoseconds>(tensorStart - featureStart).count();
  lastStage_.tensor = std::chrono::duration_cast<std::chrono::nanoseconds>(runStart - tensorStart).count();
  lastStage_.run = std::chrono::duration_cast<std::chrono::nanoseconds>(runEnd - runStart).count();

  const bool memOk = memBeforeFeature.available && memAfterFeature.available &&
                     memAfterTensor.available && memAfterRun.available;
  if (memOk) {
    lastRss_.feature = static_cast<std::int64_t>(memAfterFeature.rssBytes) -
                      static_cast<std::int64_t>(memBeforeFeature.rssBytes);
    lastRss_.tensor = static_cast<std::int64_t>(memAfterTensor.rssBytes) -
                      static_cast<std::int64_t>(memAfterFeature.rssBytes);
    lastRss_.run = static_cast<std::int64_t>(memAfterRun.rssBytes) -
                   static_cast<std::int64_t>(memAfterTensor.rssBytes);
  } else {
    lastRss_ = StageRssDelta{};
  }
  lastFixed_ = estimateFixedFeatureBytes(combinedRows, schema_);

  return readOutputs(schema_.output, tensors.front(), rows.size());
}

}  // namespace nitro::onnx::tabular::engine
