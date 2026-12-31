#include "engine/tabular_engine.hpp"

#include <chrono>
#include <iterator>
#include <limits>
#include <memory>
#include <string>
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

namespace {

// Sequence-id cell → group key. The column is a label, not a measurement, so the
// contract is a non-empty string: formatting a number (std::to_string loses
// precision past 6 significant digits) or a bool ("true") into the same key space
// would silently merge distinct series, and 1.0000001 / 1.0000002 would collide.
// Both the one-shot grouped path and the streaming path go through this check.
std::string sequenceKey(const CellValue& cell, const std::string& column, ErrorContext ctx) {
  const auto* text = std::get_if<std::string>(&cell);
  if (text == nullptr) {
    throw TabularException(TabularErrorCode::BatchValidationFailed,
                           "sequenceColumn \"" + column +
                               "\" must hold a non-empty string; numeric and boolean ids are "
                               "not accepted",
                           ctx);
  }
  if (text->empty()) {
    throw TabularException(TabularErrorCode::BatchValidationFailed,
                           "sequenceColumn \"" + column + "\" is an empty string", ctx);
  }
  return *text;
}

// One row projected out of a columnar table; absent columns stay absent.
RawRow rowFromTable(const RawTable& table, std::size_t row) {
  RawRow out;
  for (const auto& [name, cells] : table.columns) {
    if (row < cells.size()) out.emplace(name, cells[row]);
  }
  return out;
}

// Appends one row to a columnar table. A column the row does not carry extends
// with a missing cell, and a column the table does not have yet is backfilled
// with missing cells for the rows already stored.
void appendRow(RawTable& table, const RawRow& row) {
  const CellValue missing{std::monostate{}};
  for (auto& [name, cells] : table.columns) {
    const auto found = row.find(name);
    cells.push_back(found == row.end() ? missing : found->second);
  }
  for (const auto& [name, cell] : row) {
    if (table.columns.count(name) != 0) continue;
    auto& cells = table.columns[name];
    cells.assign(table.rowCount, missing);
    cells.push_back(cell);
  }
  table.rowCount += 1;
}

// Copies `count` rows out of a resolved feature matrix, keeping the slot table.
FeatureMatrix sliceMatrix(const FeatureMatrix& matrix, std::size_t from, std::size_t count) {
  FeatureMatrix out;
  out.names = matrix.names;
  out.index = matrix.index;
  const std::size_t width = matrix.width();
  out.data.assign(matrix.data.begin() + static_cast<std::ptrdiff_t>(from * width),
                  matrix.data.begin() + static_cast<std::ptrdiff_t>((from + count) * width));
  return out;
}

// Appends the rows of `src` onto `dst`, keeping the slot table; both matrices
// come from the same feature engine, so the column sets match.
void appendFeatureRows(FeatureMatrix& dst, const FeatureMatrix& src) {
  if (src.rowCount() == 0) return;
  if (dst.names.empty()) {
    dst = src;
    return;
  }
  dst.data.insert(dst.data.end(), src.data.begin(), src.data.end());
}

// Appends `rows` onto `buffer`, widening the column set on the fly; rows that
// predate a newly seen column read as missing. Used only by the §16.4.9
// forecasting stream, where the retained tail and the incoming chunk may carry
// the same columns in a different order.
void appendRawRows(RawTable& buffer, const RawTable& rows) {
  for (const auto& kv : rows.columns) {
    auto it = buffer.columns.find(kv.first);
    if (it == buffer.columns.end()) {
      std::vector<CellValue> column(buffer.rowCount, CellValue{});
      column.insert(column.end(), kv.second.begin(), kv.second.end());
      buffer.columns.emplace(kv.first, std::move(column));
    } else {
      it->second.insert(it->second.end(), kv.second.begin(), kv.second.end());
    }
  }
  // Columns absent from this chunk grow with missing values to stay aligned.
  for (auto& kv : buffer.columns) {
    if (rows.columns.find(kv.first) == rows.columns.end()) {
      kv.second.resize(buffer.rowCount + rows.rowCount, CellValue{});
    }
  }
  buffer.rowCount += rows.rowCount;
}

// Copies `count` rows starting at `from` out of a raw table.
RawTable sliceRawRows(const RawTable& table, std::size_t from, std::size_t count) {
  RawTable out;
  out.rowCount = count;
  for (const auto& kv : table.columns) {
    const auto begin = kv.second.begin() + static_cast<std::ptrdiff_t>(from);
    out.columns.emplace(kv.first, std::vector<CellValue>(begin, begin + static_cast<std::ptrdiff_t>(count)));
  }
  return out;
}

// Reduces the L per-window step rows of a per-step (§16.4.7) forward back to one
// horizon row per window. `steps` holds N*L predictions in window-major order;
// the first row of each window supplies the non-value fields (sequence id).
std::vector<Prediction> aggregateStepPredictions(std::vector<Prediction> steps,
                                                 std::size_t historyLen,
                                                 schema::TabularSchema::StepAggregation rule) {
  if (historyLen <= 1) return steps;
  const std::size_t windows = steps.size() / historyLen;
  std::vector<Prediction> out;
  out.reserve(windows);
  for (std::size_t n = 0; n < windows; ++n) {
    Prediction merged = steps[n * historyLen];
    const std::size_t width = merged.forecastValues.size();
    std::vector<double> values(width, 0.0);
    for (std::size_t h = 0; h < width; ++h) {
      switch (rule) {
        case schema::TabularSchema::StepAggregation::Last: {
          values[h] = steps[n * historyLen + historyLen - 1].forecastValues[h];
          break;
        }
        case schema::TabularSchema::StepAggregation::Mean: {
          double sum = 0.0;
          for (std::size_t l = 0; l < historyLen; ++l) {
            sum += steps[n * historyLen + l].forecastValues[h];
          }
          values[h] = sum / static_cast<double>(historyLen);
          break;
        }
        case schema::TabularSchema::StepAggregation::Sum: {
          double sum = 0.0;
          for (std::size_t l = 0; l < historyLen; ++l) {
            sum += steps[n * historyLen + l].forecastValues[h];
          }
          values[h] = sum;
          break;
        }
        case schema::TabularSchema::StepAggregation::Max: {
          double best = steps[n * historyLen].forecastValues[h];
          for (std::size_t l = 1; l < historyLen; ++l) {
            best = std::max(best, steps[n * historyLen + l].forecastValues[h]);
          }
          values[h] = best;
          break;
        }
      }
    }
    merged.forecastValues = std::move(values);
    out.push_back(std::move(merged));
  }
  return out;
}

}  // namespace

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

void TabularEngine::admitPart3(std::size_t inputRows) const {
  if (!manifest_.part3Estimate.present) {
    return;
  }
  // Static-extent models feed the exported batch K per forward, so that — not the
  // caller's row count — is the dimension the coefficient scales with.
  std::size_t effectiveRows = 0;
  if (!contract_.dynamicBatch) {
    effectiveRows = contract_.fixedBatch;
  } else if (!part3EffectiveRows(inputRows, schema_, effectiveRows)) {
    throw TabularException(TabularErrorCode::BatchTooLarge,
                           "part③ activation estimate: effective batch dimension overflows");
  }
  admitPart3Effective(effectiveRows);
}

void TabularEngine::admitPart3Windows(std::size_t closedWindows) const {
  if (!manifest_.part3Estimate.present) {
    return;
  }
  // No window closed means no forward pass, so nothing is charged — a static-extent
  // model must not pay its fixed batch for a chunk that only advances the cursor.
  const auto charge = part3StreamWindowCharge(closedWindows, schema_, contract_.dynamicBatch,
                                              contract_.fixedBatch);
  if (!charge.charged) {
    return;
  }
  if (charge.overflow) {
    throw TabularException(TabularErrorCode::BatchTooLarge,
                           "part③ activation estimate: effective batch dimension overflows");
  }
  admitPart3Effective(charge.effectiveRows);
}

void TabularEngine::admitPart3Effective(std::size_t effectiveRows) const {
  const auto admission =
      part3Admission(effectiveRows, manifest_.part3Estimate, limitsForTier(tier_));
  if (!admission.estimated || admission.withinLimit) {
    return;
  }
  if (admission.overflow) {
    throw TabularException(TabularErrorCode::BatchTooLarge,
                           "part③ activation estimate overflows on " +
                               std::to_string(effectiveRows) + " effective rows");
  }
  // Worded as an estimate, not a bound: the number is the ONNX graph's live
  // intermediate-tensor peak, and exceeding it rejects the batch instead of
  // letting the run reach the allocator unguarded.
  throw TabularException(
      TabularErrorCode::BatchTooLarge,
      "part③ activation estimate of " + std::to_string(admission.bytes) +
          " bytes (fixedBytes " + std::to_string(manifest_.part3Estimate.fixedBytes) +
          " + bytesPerRow " + std::to_string(manifest_.part3Estimate.bytesPerRow) + " × " +
          std::to_string(effectiveRows) +
          " effective rows) exceeds the provisional tier ceiling of " +
          std::to_string(limitsForTier(tier_).maxPart3Bytes) + " bytes");
}

void TabularEngine::unload() {
  model_.session.reset();
  // Release the session-private staged directory now, not at engine destruction
  // (§5.3: the cache is cleaned on unload, not on process teardown).
  model_.materializedDir.reset();
  model_.metadata = {};
  streamEngine_.reset();
  // The carried forecasting pool is per-model state: leaving it behind would both
  // hold its memory and let a sequence ID from the previous model hit an old
  // cursor after the next `load()`. Same for the parsed vocabs, which `attach()`
  // replaces anyway but which should not outlive the model that declared them.
  forecastStreams_.clear();
  forecastStreamOrder_.clear();
  vocabs_.clear();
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
  const StreamState* const rowState = streamEngine_ ? &streamEngine_->state() : nullptr;
  if (rowState == nullptr && forecastStreams_.empty()) {
    return {};
  }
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
  const auto accumulate = [&](const StreamState& state) {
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
  };

  if (rowState != nullptr) accumulate(*rowState);

  // §16.4.11: every live sequence carries its own feature state and its own
  // carried feature rows, so both terms are summed across the pool.
  std::size_t sequenceStreams = 0;
  std::size_t featureRowBytes = 0;
  std::size_t rowCount = 0;
  for (const auto& id : forecastStreamOrder_) {
    const auto found = forecastStreams_.find(id);
    if (found == forecastStreams_.end()) continue;
    ok = checkedAdd(sequenceStreams, 1, sequenceStreams);
    const ForecastStream& stream = found->second;
    if (stream.featureStream) accumulate(stream.featureStream->state());
    ok = ok && checkedMul(stream.featureRows.data.size(), sizeof(double), rowCount) &&
         checkedAdd(featureRowBytes, rowCount, featureRowBytes);
  }

  auto est = estimateStreamResidentBytes(features, cumsumEntries, cumsumBuckets,
                                         rollingEntries, rollingBuckets,
                                         prefixEntries, prefixBuckets, samples,
                                         keyBytes, kKeyPartChars, sequenceStreams,
                                         featureRowBytes);
  if (!ok) {
    est.featureMapBytes = est.cumsumBytes = est.rollingBytes = est.prefixBytes =
        est.totalBytes = std::numeric_limits<std::size_t>::max();
  }
  return est;
}

std::vector<Prediction> TabularEngine::forecast(const RawTable& rows,
                                                const RawTable* futureRows) const {
  if (schema_.task != schema::Task::Forecasting) {
    throw TabularException(TabularErrorCode::ConfigInvalid,
                           "forecast requires a schema whose task is \"forecasting\"");
  }
  return predict(rows, nullptr, futureRows);
}

std::vector<Prediction> TabularEngine::predict(const RawTable& rows, const RawTable* history,
                                               const RawTable* futureRows) const {
  if (!model_.session) {
    throw TabularException(TabularErrorCode::NotLoaded, "engine has no loaded session");
  }
  if (rows.empty()) {
    throw TabularException(TabularErrorCode::BatchEmpty, "predict received an empty batch");
  }
  const BatchLimits& limits = limitsForTier(tier_);
  if (rows.size() > limits.maxBatchRows) {
    throw TabularException(TabularErrorCode::BatchTooLarge,
                           "predict batch of " + std::to_string(rows.size()) +
                               " rows exceeds the limit of " +
                               std::to_string(limits.maxBatchRows));
  }

  if (schema_.task == schema::Task::Forecasting) {
    // Forecasting consumes a complete ordered series; explicit history is a
    // feature-context carrier for the row-per-sample tasks and does not extend
    // the forecasting window.
    if (history != nullptr) {
      throw TabularException(TabularErrorCode::ConfigInvalid,
                             "forecasting does not accept history; pass the complete "
                             "ordered series in rows");
    }
    if (schema_.sequenceColumn) {
      return runForecastGrouped(rows, futureRows);
    }
    return runForecastSeries(rows, futureRows);
  }
  if (futureRows != nullptr) {
    throw TabularException(TabularErrorCode::ConfigInvalid,
                           "futureRows is only valid for a recursive forecasting schema");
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
  if (!batchWithinBudget(rows.size(), rows.size(), schema_, nullptr, limits)) {
    throw TabularException(TabularErrorCode::BatchTooLarge,
                           "input batch exceeds the placeholder total input-size limit");
  }
  admitPart3(rows.size());
  // A static-extent model keeps its exported batch shape: the engine runs the
  // rows in K-row chunks, so the row count must be a multiple of K. Reject here
  // rather than let ORT see a mismatched shape (that would only surface as
  // MODEL_RUN_FAILED and lose the contract diagnosis).
  const std::size_t chunk = contract_.dynamicBatch ? 0 : contract_.fixedBatch;
  if (chunk != 0 && rows.size() % chunk != 0) {
    throw TabularException(TabularErrorCode::ModelContractMismatch,
                           "predict batch of " + std::to_string(rows.size()) +
                               " rows is not a multiple of the static batch of " +
                               std::to_string(chunk));
  }

  // RSS snapshots are taken outside the timed stage boundaries so the reading
  // itself does not inflate the stage wall-clock delta.
  const auto memBeforeFeature = platform::readProcessMemory();
  const auto featureStart = std::chrono::steady_clock::now();
  const FeatureEngine features(schema_, vocabs_,
                               tzProvider_ ? tzProvider_.get() : nullptr,
                               manifest_.usesFutureRows);
  const FeatureMatrix featureRows = features.compute(rows, history);
  if (chunk == 0 || rows.size() == chunk) {
    return runFeatureMatrix(featureRows, rows.size(), featureStart, memBeforeFeature, combinedRows);
  }
  // Static batch of K rows: one forward per chunk. Feature derivation already ran
  // over the whole batch (window / period operators need the full context), so
  // each chunk only slices the resolved matrix and re-runs tensor + inference.
  std::vector<Prediction> predictions;
  predictions.reserve(rows.size());
  std::int64_t stage[3] = {0, 0, 0};
  std::int64_t rssDelta[3] = {0, 0, 0};
  for (std::size_t start = 0; start < rows.size(); start += chunk) {
    const bool first = start == 0;
    const FeatureMatrix part = sliceMatrix(featureRows, start, chunk);
    auto partPredictions = runFeatureMatrix(
        part, chunk, first ? featureStart : std::chrono::steady_clock::now(),
        first ? memBeforeFeature : platform::readProcessMemory(), combinedRows);
    stage[0] += lastStage_.feature;
    stage[1] += lastStage_.tensor;
    stage[2] += lastStage_.run;
    rssDelta[0] += lastRss_.feature;
    rssDelta[1] += lastRss_.tensor;
    rssDelta[2] += lastRss_.run;
    predictions.insert(predictions.end(), std::make_move_iterator(partPredictions.begin()),
                       std::make_move_iterator(partPredictions.end()));
  }
  lastStage_ = StageNanos{stage[0], stage[1], stage[2]};
  lastRss_ = StageRssDelta{rssDelta[0], rssDelta[1], rssDelta[2]};
  lastFixed_ = estimateFixedFeatureBytes(combinedRows, schema_);
  return predictions;
}

std::vector<Prediction> TabularEngine::runForecastSeries(const RawTable& rows,
                                                        const RawTable* futureRows) const {
  const BatchLimits& limits = limitsForTier(tier_);
  const std::size_t historyLen = static_cast<std::size_t>(schema_.windowLength);
  if (schema_.multiStep == schema::TabularSchema::MultiStep::Recursive) {
    return runForecastRecursive(rows, futureRows);
  }
  if (futureRows != nullptr) {
    throw TabularException(TabularErrorCode::ConfigInvalid,
                           "a direct multi-step schema does not accept futureRows; only "
                           "multiStep \"recursive\" reads horizon covariates");
  }
  const std::size_t seriesLen = rows.size();
  // A series shorter than the window cannot form any window; reject before the
  // static-extent check so the error code does not depend on the model batch
  // type (a static batch=1 model must not surface MODEL_CONTRACT_MISMATCH here).
  if (seriesLen < historyLen && schema_.windowing == schema::TabularSchema::Windowing::Engine) {
    throw TabularException(TabularErrorCode::SeriesTooShort,
                           "forecasting series of " + std::to_string(seriesLen) +
                               " rows is shorter than windowLength " +
                               std::to_string(schema_.windowLength));
  }
  const std::vector<std::size_t> starts =
      schema_.windowing == schema::TabularSchema::Windowing::Passthrough
          ? forecastingPassthroughStarts(seriesLen, historyLen)
          : forecastingWindowStarts(seriesLen, historyLen,
                                    static_cast<std::size_t>(schema_.stride));
  const std::size_t outputRows = starts.size();
  // A static-extent model runs K windows per forward, so the derived window count
  // must be a multiple of K.
  const std::size_t windowChunk = contract_.dynamicBatch ? 0 : contract_.fixedBatch;
  if (windowChunk != 0 && outputRows % windowChunk != 0) {
    throw TabularException(TabularErrorCode::ModelContractMismatch,
                           "predict produced " + std::to_string(outputRows) +
                               " windows, which is not a multiple of the static batch of " +
                               std::to_string(windowChunk));
  }
  if (!batchWithinLimit(rows.size(), limits)) {
    throw TabularException(TabularErrorCode::BatchTooLarge,
                           "predict batch of " + std::to_string(rows.size()) +
                               " rows exceeds the limit of " +
                               std::to_string(limits.maxBatchRows));
  }
  validateForecastingOrder(rows);
  if (!batchWithinBudget(rows.size(), outputRows, schema_, nullptr, limits)) {
    throw TabularException(TabularErrorCode::BatchTooLarge,
                           "input batch exceeds the placeholder total input-size limit");
  }
  admitPart3(rows.size());

  const auto memBeforeFeature = platform::readProcessMemory();
  const auto featureStart = std::chrono::steady_clock::now();
  const FeatureEngine features(schema_, vocabs_,
                               tzProvider_ ? tzProvider_.get() : nullptr,
                               manifest_.usesFutureRows);
  const FeatureMatrix featureRows = features.compute(rows, nullptr);
  // §16.4.7 per-step layout: the model sees N*L step rows and the engine reduces
  // the L steps of each window back to one horizon row. The contract gate keeps
  // this path on a dynamic batch, so there is no window chunking here.
  const bool perStep = schema_.inputLayout == schema::TabularSchema::InputLayout::PerStep;
  const std::size_t forwardRows = perStep ? outputRows * historyLen : outputRows;
  if (windowChunk == 0 || outputRows == windowChunk) {
    auto predictions =
        runFeatureMatrix(featureRows, forwardRows, featureStart, memBeforeFeature, rows.size());
    if (perStep) {
      return aggregateStepPredictions(std::move(predictions), historyLen, schema_.stepAggregation);
    }
    return predictions;
  }
  // Static batch of K windows: each chunk owns K consecutive windows, which span
  // a contiguous block of positions in the resolved matrix. Slicing that block
  // keeps the binder's window derivation local (starts restart at 0).
  const std::size_t windowStride =
      schema_.windowing == schema::TabularSchema::Windowing::Passthrough
          ? historyLen
          : static_cast<std::size_t>(schema_.stride);
  std::vector<Prediction> predictions;
  predictions.reserve(outputRows);
  std::int64_t stage[3] = {0, 0, 0};
  std::int64_t rssDelta[3] = {0, 0, 0};
  for (std::size_t first = 0; first < outputRows; first += windowChunk) {
    const std::size_t base = starts[first];
    const std::size_t span = (windowChunk - 1) * windowStride + historyLen;
    const FeatureMatrix part = sliceMatrix(featureRows, base, span);
    const bool isFirst = first == 0;
    auto partPredictions = runFeatureMatrix(
        part, windowChunk, isFirst ? featureStart : std::chrono::steady_clock::now(),
        isFirst ? memBeforeFeature : platform::readProcessMemory(), rows.size());
    stage[0] += lastStage_.feature;
    stage[1] += lastStage_.tensor;
    stage[2] += lastStage_.run;
    rssDelta[0] += lastRss_.feature;
    rssDelta[1] += lastRss_.tensor;
    rssDelta[2] += lastRss_.run;
    predictions.insert(predictions.end(), std::make_move_iterator(partPredictions.begin()),
                       std::make_move_iterator(partPredictions.end()));
  }
  lastStage_ = StageNanos{stage[0], stage[1], stage[2]};
  lastRss_ = StageRssDelta{rssDelta[0], rssDelta[1], rssDelta[2]};
  lastFixed_ = estimateFixedFeatureBytes(rows.size(), schema_);
  return predictions;
}

std::vector<Prediction> TabularEngine::runForecastGrouped(const RawTable& rows,
                                                          const RawTable* futureRows) const {
  const std::string& column = *schema_.sequenceColumn;
  std::vector<std::pair<std::string, RawTable>> groups;
  std::unordered_map<std::string, std::size_t> groupIndex;
  for (std::size_t i = 0; i < rows.size(); ++i) {
    const CellValue* cell = rows.find(i, column);
    ErrorContext ctx;
    ctx.rowIndex = i;
    ctx.feature = column;
    ctx.source = RowSource::Rows;
    if (cell == nullptr || std::holds_alternative<std::monostate>(*cell)) {
      throw TabularException(TabularErrorCode::FeatureInvalid,
                             "sequenceColumn \"" + column + "\" has no value for row " +
                                 std::to_string(i),
                             ctx);
    }
    const std::string id = sequenceKey(*cell, column, ctx);
    auto found = groupIndex.find(id);
    if (found == groupIndex.end()) {
      found = groupIndex.emplace(id, groups.size()).first;
      groups.emplace_back(id, RawTable{});
      groups.back().second.rowCount = 0;
    }
    RawTable& series = groups[found->second].second;
    appendRow(series, rowFromTable(rows, i));
  }

  std::vector<Prediction> all;
  for (auto& [id, series] : groups) {
    auto part = runForecastSeries(series, futureRows);
    for (auto& prediction : part) prediction.sequenceId = id;
    all.insert(all.end(), std::make_move_iterator(part.begin()),
               std::make_move_iterator(part.end()));
  }
  return all;
}

std::vector<Prediction> TabularEngine::runForecastRecursive(const RawTable& rows,
                                                            const RawTable* futureRows) const {
  if (futureRows == nullptr) {
    throw TabularException(TabularErrorCode::ConfigInvalid,
                           "recursive multi-step requires futureRows carrying the horizon "
                           "covariates");
  }
  const BatchLimits& limits = limitsForTier(tier_);
  const std::size_t historyLen = static_cast<std::size_t>(schema_.windowLength);
  const std::size_t horizon = static_cast<std::size_t>(schema_.output.horizon);
  const std::size_t seriesLen = rows.size();
  if (seriesLen < historyLen) {
    throw TabularException(TabularErrorCode::SeriesTooShort,
                           "forecasting series of " + std::to_string(seriesLen) +
                               " rows is shorter than windowLength " +
                               std::to_string(schema_.windowLength));
  }
  if (futureRows->size() != horizon) {
    throw TabularException(TabularErrorCode::ConfigInvalid,
                           "futureRows carries " + std::to_string(futureRows->size()) +
                               " rows but the horizon is " + std::to_string(horizon));
  }
  if (!contract_.dynamicBatch && contract_.fixedBatch != 1) {
    throw TabularException(TabularErrorCode::ModelContractMismatch,
                           "recursive forecasting runs one window per forward; the static "
                           "batch must be 1");
  }
  if (!batchWithinLimit(seriesLen, limits) || !batchWithinLimit(futureRows->size(), limits)) {
    throw TabularException(TabularErrorCode::BatchTooLarge,
                           "recursive series or horizon rows exceed the batch row limit");
  }
  validateForecastingOrder(rows, futureRows);

  // The feedback column value is the model output of the previous step; the
  // schema load already rejected any other horizon-unknown column (§16.4.5).
  const std::string& feedback = *schema_.feedbackColumn;
  RawTable sequence;
  for (std::size_t i = 0; i < rows.size(); ++i) appendRow(sequence, rowFromTable(rows, i));

  schema::OutputBinding stepOutput = schema_.output;
  stepOutput.horizon = 1;

  std::vector<double> steps;
  steps.reserve(horizon);
  const auto memBeforeFeature = platform::readProcessMemory();
  const auto featureStart = std::chrono::steady_clock::now();

  for (std::size_t step = 0; step < horizon; ++step) {
    RawRow horizonRow = rowFromTable(*futureRows, step);
    horizonRow.erase(feedback);
    appendRow(sequence, horizonRow);

    // Re-derive the features over the whole series so far: lag / rolling / period
    // features see the observed history plus every produced step.
    const FeatureEngine features(schema_, vocabs_,
                                 tzProvider_ ? tzProvider_.get() : nullptr,
                                 /*usesFutureRows=*/true);
    const FeatureMatrix matrix = features.compute(sequence, nullptr);
    // The window ends *at* the horizon row: the appended step carries the known
    // covariates and no feedback value, so every feedback-reading feature in the
    // binding is a lag (load-time gate) and the last window row stays resolvable.
    const std::size_t windowStart = sequence.size() - historyLen;
    const FeatureMatrix window = sliceMatrix(matrix, windowStart, historyLen);
    auto forward = runFeatureMatrix(window, 1, featureStart, memBeforeFeature,
                                    sequence.size(), &stepOutput);
    if (forward.empty() || forward.front().forecastValues.empty()) {
      throw TabularException(TabularErrorCode::ModelContractMismatch,
                             "recursive step produced no forecast value");
    }
    const double value = forward.front().forecastValues.front();
    steps.push_back(value);
    // Write the produced step back so the next window sees it as observed history.
    auto& column = sequence.columns[feedback];
    column.back() = CellValue(value);
  }

  Prediction prediction;
  prediction.forecastValues = std::move(steps);
  std::vector<Prediction> out;
  out.push_back(std::move(prediction));
  return out;
}

void TabularEngine::validateForecastingOrder(const RawTable& rows,
                                             const RawTable* futureRows) const {
  const std::string& timeCol = *schema_.timeColumn;
  const auto* cal = schema_.calendar ? &*schema_.calendar : nullptr;
  UtcTimezoneProvider utcFallback;
  const ITimezoneProvider& tz = tzProvider_ ? *tzProvider_ : utcFallback;

  std::vector<long long> ordinals;
  ordinals.reserve(rows.size() + (futureRows ? futureRows->size() : 0));
  auto collect = [&](const RawTable& table, const RowSource source, const char* label) {
    for (std::size_t i = 0; i < table.size(); ++i) {
      ErrorContext ctx;
      ctx.rowIndex = i;
      ctx.feature = timeCol;
      ctx.source = source;
      const CellValue* cell = table.find(i, timeCol);
      CalendarDate date;
      if (cell == nullptr || !parseCalendarCell(*cell, cal, tz, date, ctx)) {
        throw TabularException(TabularErrorCode::InvalidTime,
                               "forecasting timeColumn \"" + timeCol +
                                   "\" has no resolvable value for " + label + " row " +
                                   std::to_string(i),
                               ctx);
      }
      ordinals.push_back(civilOrdinal(date.year, date.month, date.day));
    }
  };
  collect(rows, RowSource::Rows, "series");
  if (futureRows != nullptr) collect(*futureRows, RowSource::Future, "horizon");
  if (!isNonDecreasingTime(ordinals.size(), ordinals.data())) {
    throw TabularException(TabularErrorCode::InvalidTime,
                           "forecasting series timeColumn is not non-decreasing");
  }
}

std::vector<Prediction> TabularEngine::runFeatureMatrix(
    const FeatureMatrix& matrix, const std::size_t outputRows,
    const std::chrono::steady_clock::time_point featureStart,
    const platform::ProcessMemory& memBeforeFeature, const std::size_t estimateRows,
    const schema::OutputBinding* outputOverride) const {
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

  return readOutputs(outputOverride ? *outputOverride : schema_.output, tensors.front(),
                     outputRows);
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
  admitPart3(rows.size());

  // §16.4.9: forecasting streams over the raw rows it retains, not over the
  // row-feature state machine below (which resolves one chunk in isolation).
  if (schema_.task == schema::Task::Forecasting) {
    return processForecastChunk(rows);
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

std::size_t TabularEngine::forecastStreamLookback() const {
  if (!contract_.dynamicBatch) {
    throw TabularException(TabularErrorCode::ConfigInvalid,
                           "streaming forecasting requires a dynamic batch axis");
  }
  if (schema_.multiStep == schema::TabularSchema::MultiStep::Recursive) {
    throw TabularException(TabularErrorCode::ConfigInvalid,
                           "multiStep recursive cannot run on the streaming chunk path");
  }
  if (schema_.inputLayout == schema::TabularSchema::InputLayout::PerStep) {
    // Per-step binds N*L rows and aggregates them back; the chunk path closes a
    // variable number of windows per call, so this layout stays one-shot only.
    throw TabularException(TabularErrorCode::ConfigInvalid,
                           "inputLayout perStep cannot run on the streaming chunk path");
  }

  bool hasLag = false;
  bool closesOverStart = false;
  std::size_t lookback = static_cast<std::size_t>(schema_.windowLength) - 1;
  for (const auto& feature : schema_.continuous) {
    if (feature.op == "lag") {
      hasLag = true;
      lookback = std::max(lookback, static_cast<std::size_t>(feature.lagSteps));
      continue;
    }
    if (feature.op == "cumsum") {
      closesOverStart = true;
      continue;
    }
    if (feature.op == "share") {
      const auto scope = feature.scope.value_or(schema::ShareScope::Batch);
      if (scope == schema::ShareScope::Batch) {
        throw TabularException(TabularErrorCode::ConfigInvalid,
                               "feature \"" + feature.name +
                                   "\": a batch-scope share needs the closed batch denominator");
      }
      if (scope == schema::ShareScope::Prefix) closesOverStart = true;
      continue;
    }
    if (feature.op == "yoy" || feature.op == "mom") {
      throw TabularException(TabularErrorCode::ConfigInvalid,
                             "feature \"" + feature.name + "\" op \"" + feature.op +
                                 "\": aligned-period features need the period slice");
    }
    if (feature.op == "trend_slope") {
      throw TabularException(TabularErrorCode::ConfigInvalid,
                             "feature \"" + feature.name +
                                 "\": trend_slope is not ported to the chunk path");
    }
    if (feature.op.rfind("rolling_", 0) == 0 && feature.window) {
      if (feature.window->kind != schema::WindowKind::Rows) {
        throw TabularException(TabularErrorCode::ConfigInvalid,
                               "feature \"" + feature.name +
                                   "\": a duration window cannot run on the streaming chunk path");
      }
      lookback = std::max(lookback, static_cast<std::size_t>(feature.window->size));
    }
  }

  // No lag: every feature is evaluated once per row by the incremental engine and
  // the resolved values are carried, so the raw tail can stay empty.
  if (!hasLag) return 0;
  if (closesOverStart) {
    throw TabularException(TabularErrorCode::ConfigInvalid,
                           "streaming forecasting cannot mix lag with cumsum / prefix "
                           "share: the tail-recompute path cannot rebuild a "
                           "series-start aggregate");
  }
  if (lookback > kMaxForecastStreamLookback) {
    throw TabularException(TabularErrorCode::ConfigInvalid,
                           "forecast stream lookback of " + std::to_string(lookback) +
                               " rows exceeds the limit of " +
                               std::to_string(kMaxForecastStreamLookback));
  }
  return lookback;
}

TabularEngine::ForecastStream TabularEngine::cloneStream(const ForecastStream& source) {
  ForecastStream draft;
  draft.buffer = source.buffer;
  draft.bufferStart = source.bufferStart;
  draft.totalRows = source.totalRows;
  draft.nextWindow = source.nextWindow;
  draft.hasLastOrdinal = source.hasLastOrdinal;
  draft.lastOrdinal = source.lastOrdinal;
  draft.featureRows = source.featureRows;
  draft.featureStartRow = source.featureStartRow;
  if (source.featureStream) {
    draft.featureStream = std::make_unique<StreamingFeatureEngine>(*source.featureStream);
  }
  return draft;
}

std::vector<Prediction> TabularEngine::processForecastChunk(const RawTable& rows) {
  if (rows.empty()) {
    throw TabularException(TabularErrorCode::BatchEmpty, "streaming chunk is empty");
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
  // No part③ charge here: a chunk's forward batch is the windows it closes, and that
  // count is only known per series once the carried tail is taken into account (see
  // processForecastSeriesChunk, which charges admitPart3Windows before each forward).
  // Charging the chunk row count would derive windows from it a second time and
  // undercount any chunk shorter than windowLength.
  // Throws when the schema cannot run chunked; done before any state changes.
  const std::size_t lookback = forecastStreamLookback();

  // One job per series in this chunk: the durable stream is never touched while a
  // chunk is in flight. Each job carries an independent draft (a deep copy of the
  // carried state, or a cold one for a new ID) and the windows it closed. Any
  // failure while processing a group or during its forward pass leaves the
  // durable streams untouched — no advanced cursor, no appended tail, no empty
  // stream for an unseen ID. (Allocation failure *inside* the promote loop below
  // is not covered: that would need a transaction framework for an OOM case that
  // carries no partial-write hazard beyond a single series state.)
  struct Job {
    std::string id;
    RawTable rows;  // this group's rows; the non-grouped path reads `rows` directly
    ForecastStream draft;
    bool isNew = false;
    std::vector<Prediction> predictions;
  };

  std::vector<Job> jobs;
  if (!schema_.sequenceColumn) {
    Job job;
    const auto slot = forecastStreams_.find({});
    job.isNew = slot == forecastStreams_.end();
    if (!job.isNew) job.draft = cloneStream(slot->second);
    jobs.push_back(std::move(job));
  } else {
    // §16.4.11: split the chunk by series ID, preserving each series' relative row
    // order. Groups are emitted in this chunk's first-appearance order, matching
    // the one-shot grouped path (§16.4.6).
    const std::string& column = *schema_.sequenceColumn;
    std::unordered_map<std::string, std::size_t> groupIndex;
    for (std::size_t i = 0; i < rows.size(); ++i) {
      const CellValue* cell = rows.find(i, column);
      ErrorContext ctx;
      ctx.rowIndex = i;
      ctx.feature = column;
      ctx.source = RowSource::Rows;
      if (cell == nullptr || std::holds_alternative<std::monostate>(*cell)) {
        throw TabularException(TabularErrorCode::FeatureInvalid,
                               "sequenceColumn \"" + column + "\" has no value for streaming row " +
                                   std::to_string(i),
                               ctx);
      }
      const std::string id = sequenceKey(*cell, column, ctx);
      auto found = groupIndex.find(id);
      if (found == groupIndex.end()) {
        found = groupIndex.emplace(id, jobs.size()).first;
        Job job;
        job.id = id;
        const auto slot = forecastStreams_.find(id);
        job.isNew = slot == forecastStreams_.end();
        if (!job.isNew) job.draft = cloneStream(slot->second);
        jobs.push_back(std::move(job));
      }
      appendRow(jobs[found->second].rows, rowFromTable(rows, i));
    }
    std::size_t newStreams = 0;
    for (const auto& job : jobs) {
      if (job.isNew) ++newStreams;
    }
    if (newStreams != 0 &&
        forecastStreams_.size() + newStreams > kMaxForecastStreamSequences) {
      throw TabularException(TabularErrorCode::BatchTooLarge,
                             "streaming forecasting already carries " +
                                 std::to_string(forecastStreams_.size()) +
                                 " series states; this chunk's new series would exceed the limit of " +
                                 std::to_string(kMaxForecastStreamSequences));
    }
  }

  for (auto& job : jobs) {
    const RawTable& jobRows = schema_.sequenceColumn ? job.rows : rows;
    job.predictions = processForecastSeriesChunk(job.id, jobRows, lookback, job.draft);
  }

  // Every forward pass succeeded. Build the whole reply and reserve the
  // bookkeeping containers before promoting anything, so a failed allocation
  // cannot land between one series and the next: either the chunk commits whole
  // or the durable streams stay as they were.
  std::size_t totalPredictions = 0;
  std::size_t newStreams = 0;
  for (const auto& job : jobs) {
    totalPredictions += job.predictions.size();
    if (job.isNew) ++newStreams;
  }
  std::vector<Prediction> all;
  all.reserve(totalPredictions);
  for (auto& job : jobs) {
    all.insert(all.end(), std::make_move_iterator(job.predictions.begin()),
               std::make_move_iterator(job.predictions.end()));
  }
  forecastStreamOrder_.reserve(forecastStreamOrder_.size() + newStreams);
  forecastStreams_.reserve(forecastStreams_.size() + newStreams);
  for (auto& job : jobs) {
    if (job.isNew) forecastStreamOrder_.push_back(job.id);
    forecastStreams_[job.id] = std::move(job.draft);
  }
  return all;
}

std::vector<Prediction> TabularEngine::processForecastSeriesChunk(const std::string& id,
                                                                 const RawTable& rows,
                                                                 std::size_t lookback,
                                                                 ForecastStream& stream) {
  const BatchLimits& limits = limitsForTier(tier_);
  const bool incremental = lookback == 0;
  const std::size_t historyLen = static_cast<std::size_t>(schema_.windowLength);
  // A passthrough schema cuts non-overlapping blocks, so its slide equals L.
  const std::size_t stride =
      schema_.windowing == schema::TabularSchema::Windowing::Passthrough
          ? historyLen
          : static_cast<std::size_t>(schema_.stride);

  // Arrival order must keep the series time-ordered chunk to chunk, otherwise the
  // windows are formed over a reordered sequence (silently wrong horizon).
  if (schema_.timeColumn) {
    const std::string& timeCol = *schema_.timeColumn;
    const auto* cal = schema_.calendar ? &*schema_.calendar : nullptr;
    UtcTimezoneProvider utcFallback;
    const ITimezoneProvider& tz = tzProvider_ ? *tzProvider_ : utcFallback;
    for (std::size_t i = 0; i < rows.size(); ++i) {
      ErrorContext ctx;
      ctx.rowIndex = i;
      ctx.feature = timeCol;
      ctx.source = RowSource::Rows;
      CalendarDate date;
      const CellValue* cell = rows.find(i, timeCol);
      if (cell == nullptr || !parseCalendarCell(*cell, cal, tz, date, ctx)) {
        throw TabularException(TabularErrorCode::InvalidTime,
                               "forecasting timeColumn \"" + timeCol +
                                   "\" has no resolvable value for streaming row " +
                                   std::to_string(i),
                               ctx);
      }
      const long long ordinal = civilOrdinal(date.year, date.month, date.day);
      if (stream.hasLastOrdinal && ordinal < stream.lastOrdinal) {
        throw TabularException(TabularErrorCode::InvalidTime,
                               "forecasting stream timeColumn went backwards at chunk row " +
                                   std::to_string(i));
      }
      stream.lastOrdinal = ordinal;
      stream.hasLastOrdinal = true;
    }
  }
  const auto tag = [&id](std::vector<Prediction>& predictions) {
    if (id.empty()) return;
    for (auto& prediction : predictions) prediction.sequenceId = id;
  };


  // Nothing below mutates the durable carried state before the forward pass
  // succeeds: the chunk is drafted, then committed.
  const std::size_t totalRows = stream.totalRows + rows.size();
  const std::size_t windowCount =
      totalRows < historyLen
          ? 0
          : (schema_.windowing == schema::TabularSchema::Windowing::Passthrough
                 ? totalRows / historyLen
                 : (totalRows - historyLen) / stride + 1);
  const std::size_t newWindows = windowCount - stream.nextWindow;
  const std::size_t firstStart = stream.nextWindow * stride;
  const std::size_t lastEnd = newWindows == 0 ? 0 : (windowCount - 1) * stride + historyLen;
  // Charge the windows this chunk closes — tail included — because that is the batch
  // the forward below actually sends. Still before any durable mutation: `stream` is a
  // draft that the caller discards when this throws.
  admitPart3Windows(newWindows);
  const auto memBeforeFeature = platform::readProcessMemory();
  const auto featureStart = std::chrono::steady_clock::now();
  std::vector<Prediction> predictions;

  if (incremental) {
    if (!stream.featureStream) {
      stream.featureStream = std::make_unique<StreamingFeatureEngine>(
          schema_, vocabs_, tzProvider_ ? tzProvider_.get() : nullptr,
          manifest_.usesFutureRows, limits);
    }
    // One incremental pass over the new rows only: rolling / cumsum / prefix
    // share continue from the carried state instead of being rebuilt.
    FeatureMatrix chunk = stream.featureStream->processChunk(rows);
    if (newWindows != 0) {
      if (newWindows > limits.maxBatchRows) {
        throw TabularException(TabularErrorCode::BatchTooLarge,
                               "streaming chunk closed " + std::to_string(newWindows) +
                                   " windows, which exceeds the limit of " +
                                   std::to_string(limits.maxBatchRows));
      }
      FeatureMatrix combined = stream.featureRows;
      appendFeatureRows(combined, chunk);
      const FeatureMatrix windows =
          sliceMatrix(combined, firstStart - stream.featureStartRow, lastEnd - firstStart);
      predictions = runFeatureMatrix(windows, newWindows, featureStart, memBeforeFeature,
                                     totalRows);
    }
    appendFeatureRows(stream.featureRows, chunk);
    stream.featureStream->commitDraft();
    stream.totalRows = totalRows;
    stream.nextWindow = windowCount;
    // Only the rows the next window still reaches are kept.
    const std::size_t nextStart = windowCount * stride;
    if (nextStart >= stream.featureStartRow + stream.featureRows.rowCount()) {
      stream.featureRows = FeatureMatrix{};
      stream.featureStartRow = nextStart;
    } else if (nextStart > stream.featureStartRow) {
      const std::size_t drop = nextStart - stream.featureStartRow;
      stream.featureRows =
          sliceMatrix(stream.featureRows, drop, stream.featureRows.rowCount() - drop);
      stream.featureStartRow = nextStart;
    }
    tag(predictions);
    return predictions;
  }

  // lag-bearing schemas: a bounded raw tail is retained and the window features
  // are rebuilt over it on every chunk (lag reads positions before the window).
  appendRawRows(stream.buffer, rows);
  if (newWindows != 0) {
    if (newWindows > limits.maxBatchRows) {
      throw TabularException(TabularErrorCode::BatchTooLarge,
                             "streaming chunk closed " + std::to_string(newWindows) +
                                 " windows, which exceeds the limit of " +
                                 std::to_string(limits.maxBatchRows));
    }
    // Feature lookback rows sit ahead of the first window; keep them in the slice
    // so window / lag operators resolve exactly like the one-shot path.
    const std::size_t fromGlobal = firstStart >= lookback ? firstStart - lookback : 0;
    const std::size_t fromLocal = fromGlobal - stream.bufferStart;
    const RawTable slice =
        sliceRawRows(stream.buffer, fromLocal, lastEnd - stream.bufferStart - fromLocal);
    const FeatureEngine features(schema_, vocabs_, tzProvider_ ? tzProvider_.get() : nullptr,
                                 manifest_.usesFutureRows);
    const FeatureMatrix matrix = features.compute(slice, nullptr);
    // The binder derives the window starts from the matrix it receives, so hand it
    // exactly the rows the new windows cover, starting at the lookback offset.
    const FeatureMatrix windows = sliceMatrix(matrix, firstStart - fromGlobal, lastEnd - firstStart);
    predictions = runFeatureMatrix(windows, newWindows, featureStart, memBeforeFeature,
                                   totalRows);
  }
  stream.totalRows = totalRows;
  stream.nextWindow = windowCount;
  // Retain only what the next window (or the next chunk's partial row) needs.
  const std::size_t nextStart = windowCount * stride;
  const std::size_t keepFrom = nextStart >= lookback ? nextStart - lookback : 0;
  if (keepFrom < stream.totalRows) {
    const std::size_t drop = keepFrom - stream.bufferStart;
    if (drop != 0) {
      stream.buffer = sliceRawRows(stream.buffer, drop, stream.buffer.rowCount - drop);
      stream.bufferStart = keepFrom;
    }
  } else {
    stream.buffer = RawTable{};
    stream.bufferStart = stream.totalRows;
  }
  tag(predictions);
  return predictions;
}

void TabularEngine::resetStream() {
  if (streamEngine_) {
    streamEngine_->resetStream();
  }
  forecastStreams_.clear();
  forecastStreamOrder_.clear();
}

}  // namespace nitro::onnx::tabular::engine
