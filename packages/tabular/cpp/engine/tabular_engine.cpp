#include "engine/tabular_engine.hpp"

#include <chrono>
#include <limits>
#include <memory>
#include <variant>

#include "TabularErrors.hpp"
#include "engine/batch_limit.hpp"
#include "engine/error_mapping.hpp"
#include "engine/forecast.hpp"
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
  streamEngine_.reset();
}

std::vector<std::string> TabularEngine::activeProviders() const {
  if (!model_.session) {
    return {};
  }
  return model_.session->activeProviders();
}

std::vector<core::ExecutionEvidence> TabularEngine::executionEvidence() const {
  if (!model_.session) {
    return {};
  }
  return model_.session->finishProfilingAndGetEvidence();
}

VocabResidentEstimate TabularEngine::vocabResident() const {
  std::size_t entries = 0;
  std::size_t buckets = 0;
  std::size_t keyBytes = 0;
  bool ok = true;
 for (const auto& [name, vocab] : vocabs_) {
    ok = checkedAdd(entries, vocab.size(), entries);
    ok = checkedAdd(buckets, vocab.bucketCount(), buckets);
    ok = checkedAdd(keyBytes, vocab.keyBytes(), keyBytes);
  }
  auto est = estimateVocabResidentBytes(entries, buckets, keyBytes);
  if (!ok) {
    est.entryBytes = est.keyBytesEstimated = est.totalBytes =
        std::numeric_limits<std::size_t>::max();
  }
  return est;
}

StreamResidentEstimate TabularEngine::streamResident() const {
  if (!streamEngine_) {
    return {};
  }
  const auto& state = streamEngine_->state();
  std::size_t features = 0;
  std::size_t cumsumEntries = 0;
  std::size_t cumsumBuckets = 0;
  std::size_t rollingEntries = 0;
  std::size_t rollingBuckets = 0;
  std::size_t prefixEntries = 0;
  std::size_t prefixBuckets = 0;
  std::size_t samples = 0;
  std::size_t keyBytes = 0;
  bool ok = true;
  for (const auto& [featureName, featureState] : state.features) {
    ok = checkedAdd(features, 1, features);
    ok = checkedAdd(cumsumEntries, featureState.cumsum.size(), cumsumEntries);
    ok = checkedAdd(cumsumBuckets, featureState.cumsum.bucket_count(), cumsumBuckets);
 ok = checkedAdd(rollingEntries, featureState.rolling.size(), rollingEntries);
    ok = checkedAdd(rollingBuckets, featureState.rolling.bucket_count(), rollingBuckets);
    ok = checkedAdd(prefixEntries, featureState.prefix.size(), prefixEntries);
    ok = checkedAdd(prefixBuckets, featureState.prefix.bucket_count(), prefixBuckets);
    for (const auto& [group, rollingState] : featureState.rolling) {
      ok = checkedAdd(samples, rollingState.samples.size(), samples);
    }
    for (const auto& [group, _] : featureState.cumsum) {
      ok = checkedAdd(keyBytes, group.size(), keyBytes);
    }
    for (const auto& [group, _] : featureState.rolling) {
      ok = checkedAdd(keyBytes, group.size(), keyBytes);
    }
    for (const auto& [group, _] : featureState.prefix) {
      ok = checkedAdd(keyBytes, group.size(), keyBytes);
    }
  }
  auto est = estimateStreamResidentBytes(features, cumsumEntries, cumsumBuckets,
                                         rollingEntries, rollingBuckets,
                                         prefixEntries, prefixBuckets, samples,
                                         keyBytes);
  if (!ok) {
    est.featureMapBytes = est.cumsumBytes = est.rollingBytes = est.prefixBytes =
        est.totalBytes = std::numeric_limits<std::size_t>::max();
  }
  return est;
}

std::vector<Prediction> TabularEngine::predict(const RawTable& rows,
                                               const RawTable* history) const {
  if (!model_.session) {
    throw TabularException(TabularErrorCode::NotLoaded, "engine has no loaded session");
  }
  if (rows.empty()) {
    throw TabularException(TabularErrorCode::BatchEmpty, "predict received an empty batch");
  }
  const bool forecasting = schema_.task == schema::Task::Forecasting;
  const std::size_t seriesLen = rows.size();
  // A series shorter than the window cannot form any window; reject before the
  // static-extent check so the error code does not depend on the model batch
  // type (a static batch=1 model must not surface MODEL_CONTRACT_MISMATCH here).
  if (forecasting &&
      seriesLen < static_cast<std::size_t>(schema_.windowLength)) {
    throw TabularException(TabularErrorCode::SeriesTooShort,
                           "forecasting series of " + std::to_string(seriesLen) +
                               " rows is shorter than windowLength " +
                               std::to_string(schema_.windowLength));
  }
  // Forecasting batches over the derived window count, not the sequence length;
  // the static-extent pair check applies to the actual result batch in both cases.
  const std::size_t outputRows = forecasting
      ? forecastingWindowCount(seriesLen, static_cast<std::size_t>(schema_.windowLength),
                               static_cast<std::size_t>(schema_.stride))
      : seriesLen;
  if (!contract_.dynamicBatch && outputRows != contract_.fixedBatch) {
    throw TabularException(TabularErrorCode::ModelContractMismatch,
                           forecasting
                               ? "predict produced " + std::to_string(outputRows) +
                                     " windows, which does not match the static batch of " +
                                     std::to_string(contract_.fixedBatch)
                               : "predict batch of " + std::to_string(rows.size()) +
                                     " rows does not match the static batch of " +
                                     std::to_string(contract_.fixedBatch));
  }
  const BatchLimits& limits = limitsForTier(tier_);
  if (!batchWithinLimit(rows.size(), limits)) {
    throw TabularException(TabularErrorCode::BatchTooLarge,
                           "predict batch of " + std::to_string(rows.size()) +
                               " rows exceeds the limit of " +
                               std::to_string(limits.maxBatchRows));
  }

  // Forecasting consumes a complete ordered series; explicit history is a
  // feature-context carrier for the row-per-sample tasks and does not extend the
  // forecasting window. Reject it up front rather than letting history rows feed
  // feature derivation while the slicing window still falls short.
  if (forecasting && history != nullptr) {
    throw TabularException(TabularErrorCode::ConfigInvalid,
                           "forecasting does not accept history; pass the complete "
                           "ordered series in rows");
  }
  if (forecasting) {
    validateForecastingOrder(rows);
  }

  // History rows are prepended to the combined candidate matrix, so the row
  // safeguard and feature-matrix budget cover rows + history together; the
  // input tensor and result vectors still cover the predict rows only.
  const std::size_t historySize = history ? history->size() : 0;
  if (historySize > limits.maxHistoryRows) {
    throw TabularException(TabularErrorCode::BatchTooLarge,
                           "history of " + std::to_string(historySize) +
                               " rows exceeds the limit of " +
                               std::to_string(limits.maxHistoryRows));
  }
  if (rows.size() > std::numeric_limits<std::size_t>::max() - historySize) {
    throw TabularException(TabularErrorCode::BatchTooLarge,
                           "rows + history row count overflows");
  }
  const std::size_t combinedRows = rows.size() + historySize;
  if (!batchWithinLimit(combinedRows, limits)) {
    throw TabularException(TabularErrorCode::BatchTooLarge,
                           "combined batch (rows + history) of " +
                               std::to_string(combinedRows) +
                               " rows exceeds the limit of " +
                               std::to_string(limits.maxBatchRows));
  }
  if (!batchWithinBudget(rows.size(), outputRows, schema_, nullptr, limits)) {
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
  return runFeatureMatrix(featureRows, outputRows, featureStart, memBeforeFeature, combinedRows);
}

void TabularEngine::validateForecastingOrder(const RawTable& rows) const {
  const std::string& timeCol = *schema_.timeColumn;
  const auto* cal = schema_.calendar ? &*schema_.calendar : nullptr;
  UtcTimezoneProvider utcFallback;
  const ITimezoneProvider& tz = tzProvider_ ? *tzProvider_ : utcFallback;

  std::vector<long long> ordinals;
  ordinals.reserve(rows.size());
  for (std::size_t i = 0; i < rows.size(); ++i) {
    ErrorContext ctx;
    ctx.rowIndex = i;
    ctx.feature = timeCol;
    ctx.source = RowSource::Rows;
    const CellValue* cell = rows.find(i, timeCol);
    CalendarDate date;
    if (cell == nullptr || !parseCalendarCell(*cell, cal, tz, date, ctx)) {
      throw TabularException(TabularErrorCode::InvalidTime,
                             "forecasting timeColumn \"" + timeCol + "\" has no resolvable "
                             "value for row " + std::to_string(i), ctx);
    }
    ordinals.push_back(civilOrdinal(date.year, date.month, date.day));
  }
  if (!isNonDecreasingTime(ordinals.size(), ordinals.data())) {
    throw TabularException(TabularErrorCode::InvalidTime,
                           "forecasting series timeColumn is not non-decreasing");
  }
}

std::vector<Prediction> TabularEngine::runFeatureMatrix(
    const FeatureMatrix& matrix, const std::size_t outputRows,
    const std::chrono::steady_clock::time_point featureStart,
    const platform::ProcessMemory& memBeforeFeature, std::size_t estimateRows) const {
  const auto tensorStart = std::chrono::steady_clock::now();
  const auto memAfterFeature = platform::readProcessMemory();

  std::vector<std::vector<std::uint8_t>> scratch;
  auto views = buildInputs(schema_, matrix, scratch);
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
  lastFixed_ = estimateFixedFeatureBytes(estimateRows, schema_);

  return readOutputs(schema_.output, tensors.front(), outputRows);
}

std::vector<Prediction> TabularEngine::processChunk(const RawTable& rows) {
  if (!model_.session) {
    throw TabularException(TabularErrorCode::NotLoaded, "engine has no loaded session");
  }
  if (rows.empty()) {
    throw TabularException(TabularErrorCode::BatchEmpty, "processChunk received an empty chunk");
  }
  // A static-extent model feeds one fixed batch; the streaming chunk path runs on
  // the dynamic batch axis only.
  if (!contract_.dynamicBatch && rows.size() != contract_.fixedBatch) {
    throw TabularException(TabularErrorCode::ModelContractMismatch,
                           "streaming chunk of " + std::to_string(rows.size()) +
                               " rows does not match the static batch of " +
                               std::to_string(contract_.fixedBatch));
  }
  const BatchLimits& limits = limitsForTier(tier_);
  if (!batchWithinLimit(rows.size(), limits)) {
    throw TabularException(TabularErrorCode::BatchTooLarge,
                           "streaming chunk of " + std::to_string(rows.size()) +
                               " rows exceeds the limit of " +
                               std::to_string(limits.maxBatchRows));
  }
  if (!batchWithinBudget(rows.size(), schema_, nullptr, limits)) {
    throw TabularException(TabularErrorCode::BatchTooLarge,
                           "streaming chunk exceeds the placeholder total input-size limit");
  }

  const auto memBeforeFeature = platform::readProcessMemory();
  const auto featureStart = std::chrono::steady_clock::now();
  if (!streamEngine_) {
    streamEngine_ = std::make_unique<StreamingFeatureEngine>(
        schema_, vocabs_, tzProvider_ ? tzProvider_.get() : nullptr,
        manifest_.usesFutureRows, limits);
  }
  const FeatureMatrix featureRows = streamEngine_->processChunk(rows);
  const auto outcome = runFeatureMatrix(featureRows, rows.size(), featureStart,
                                        memBeforeFeature, rows.size());
  // Tensor build and ORT run succeeded; promote the drafted incremental state.
  // On any earlier throw the draft is dropped and the durable state stays put.
  streamEngine_->commitDraft();
  return outcome;
}

void TabularEngine::resetStream() {
  if (streamEngine_) {
    streamEngine_->resetStream();
  }
}

}  // namespace nitro::onnx::tabular::engine
