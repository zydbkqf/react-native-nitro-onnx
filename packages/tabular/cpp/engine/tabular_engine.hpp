#pragma once

#include <chrono>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "engine/binder.hpp"
#include "engine/batch_limit.hpp"
#include "engine/contract.hpp"
#include "engine/calendar.hpp"
#include "engine/feature_engine.hpp"
#include "engine/loaded_model.hpp"
#include "engine/vocab_lookup.hpp"
#include "nitro_onnx/core/execution_evidence.hpp"
#include "platform/process_memory.hpp"
#include "schema/tabular_schema.hpp"

namespace nitro::onnx::tabular::engine {

// Nanosecond timings for the three engine-side predict stages. The Nitro
// boundary row conversion lives in the session layer; the output parse/marshal
// is not timed here.
struct StageNanos {
  std::int64_t feature = 0;
  std::int64_t tensor = 0;
  std::int64_t run = 0;
};

// Observation-only process-wide RSS delta (bytes) for the three engine stages.
// A delta is `rssAfter - rssBefore`; it may be negative (the OS returns pages
// or another thread releases memory), and it is a process-wide net change, not a
// per-stage allocation. When the platform cannot read RSS, all deltas are 0.
struct StageRssDelta {
  std::int64_t feature = 0;
  std::int64_t tensor = 0;
  std::int64_t run = 0;
};

// Largest feature lookback (rows retained ahead of the next window start) the
// §16.4.9 forecasting stream will keep. Bounded so a pathological lag / rolling
// window cannot turn the carried tail into an unbounded buffer.
constexpr std::size_t kMaxForecastStreamLookback = 4096;

// Largest number of concurrently live per-sequence forecast streams (§16.4.11).
// A grouped schema keeps one cursor and one feature state per series ID, so a
// high-cardinality sequence column would otherwise grow the carried state without
// bound. Exceeding it fails closed instead of evicting: dropping a series cursor
// would silently restart its windows.
constexpr std::size_t kMaxForecastStreamSequences = 256;

// The orchestration half of one loaded session: it owns the core session, the
// verified schema/manifest and the resolved contract, and turns resolved feature
// rows into predictions. State machine / admission lives in the Nitro object
// layer (state/TabularLoadState.hpp); this class is only called once loaded.
//
// History rows are prepended to the batch for window / period / share candidate
// matching; predictions are returned for the requested rows only.
class TabularEngine {
 public:
  TabularEngine() = default;

  // Attaches a loaded core session plus its parsed schema, manifest and the
  // contract check that already ran. Called by the load assembly path.
  void attach(LoadedModelSession model, schema::TabularSchema schema, schema::Manifest manifest,
              ResolvedContract contract,
              std::unordered_map<std::string, engine::VocabLookup> vocabs,
              std::shared_ptr<engine::ITimezoneProvider> tzProvider);

  // Releases the core session and cached schema/manifest. Idempotent.
  void unload();

  // Selects the static admission-cap group (design §11.4). Defaults to the
  // mid-tier; called once from the load path before any predict/processChunk.
  void setAdmissionTier(MemoryTier tier) noexcept { tier_ = tier; }

  bool isLoaded() const { return static_cast<bool>(model_.session); }

  // Runs one batch. Throws BATCH_EMPTY on an empty batch, BATCH_TOO_LARGE when
  // the row count exceeds the safeguard limit, and a coded TabularException on
  // a core failure or output validation violation.
  //
  // A forecasting schema takes one complete ordered series in `rows` (or one
  // grouped multi-series table when `sequenceColumn` is declared); `history` is
  // rejected there and `futureRows` is only consumed by a recursive schema.
  std::vector<Prediction> predict(const RawTable& rows, const RawTable* history = nullptr,
                                  const RawTable* futureRows = nullptr) const;

  // §16.4 dedicated forecasting entry: same admission as `predict`, but the
  // schema must be forecasting and `futureRows` carries the horizon covariates a
  // recursive schema needs. Rejects CONFIG_INVALID on a non-forecasting schema.
  std::vector<Prediction> forecast(const RawTable& rows,
                                   const RawTable* futureRows = nullptr) const;

  // §16.2 streaming counterpart of `predict`. Feeds one chunk in arrival order;
  // the bounded incremental aggregates (rows-kind rolling, cumsum, prefix share)
  // are carried across chunks in a lazily built `StreamingFeatureEngine`. A
  // schema with a batch-closure or an unported feature is rejected when the
  // first chunk arrives (ConfigInvalid). `resetStream()` drops the carried state.
  //
  // A forecasting schema streams through `processForecastChunk` instead. With a
  // `sequenceColumn` the chunk is split by series ID and each series keeps its
  // own cursor and feature state (§16.4.11); rows of one series may be spread
  // over several chunks in any interleaving, but must stay time-ordered within
  // that series.
  std::vector<Prediction> processChunk(const RawTable& rows);
  // Drops all carried incremental state; the next chunk starts cold. No-op when
  // the streaming engine was never built.
  void resetStream();

  // True once a streaming path has built its state machine (after the first
  // successful `processChunk`): the row-feature engine or, on a forecasting
  // schema, the per-sequence stream pool. Observation only; does not gate the
  // one-shot path.
  bool isStreaming() const noexcept {
    return static_cast<bool>(streamEngine_) || !forecastStreams_.empty();
  }

  const schema::TabularSchema& schema() const { return schema_; }

  // IO-endpoint attribution of the loaded session (core NativeSession::activeProviders);
  // empty when unloaded or ORT exposes no device. Evidence, not a node-level report.
  std::vector<std::string> activeProviders() const;

  // Node-level per-EP evidence (core NativeSession::executionEvidence). Ends
  // profiling first (idempotent); empty when unloaded. Distinct from the
  // endpoint-only `activeProviders()`.
  std::vector<::nitro_onnx::core::ExecutionEvidence> executionEvidence() const;

  // Stage timings recorded by the most recent predict; empty before the first
  // run. Read under the session-layer mutex by the session getter.
  const StageNanos& lastStageTiming() const noexcept { return lastStage_; }

  // Stage RSS deltas recorded by the most recent predict; zero before the first
  // run. Read under the session-layer mutex by the session getter.
  const StageRssDelta& lastRssDelta() const noexcept { return lastRss_; }

  // Observation-only fixed-width feature slots estimated for the most recent
  // batch; not an admission cap. See estimateFixedFeatureBytes for the scope.
  const FeatureFixedEstimate& lastFixedEstimate() const noexcept { return lastFixed_; }

  // Observation-only resident-byte estimate for the loaded category vocab maps;
  // not an admission cap and not a whole-process upper bound.
  VocabResidentEstimate vocabResident() const;

  // Observation-only resident-byte estimate for the carried streaming state;
  // zero before the first chunk. Not an admission cap.
  StreamResidentEstimate streamResident() const;

  // True when the loaded manifest carries the §11.4 part ③ model-level activation
  // estimate. False is the "no part ③ estimate" state: the admission gate then
  // charges parts ① + ④ only, which is the pre-existing behaviour, and it must not
  // be read as "part ③ is zero" or as a passed full memory budget.
  bool hasPart3Estimate() const { return manifest_.part3Estimate.present; }
  const schema::Part3Estimate& part3Estimate() const { return manifest_.part3Estimate; }

 private:
  // §11.4 part ③ admission: charges the manifest's model-level activation estimate
  // against the tier ceiling (peak ≈ fixedBytes + bytesPerRow × effectiveRows).
  // The effective batch dimension is the one ORT sees — derived windows for
  // forecasting, N × windowLength for the per-step layout, the exported batch K on
  // a static-extent model — not necessarily the caller's row count. Throws
  // BATCH_TOO_LARGE when the estimate overflows or exceeds the provisional ceiling;
  // a manifest without the field changes nothing.
  void admitPart3(std::size_t inputRows) const;

  // Streaming forecasting variant: `closedWindows` is the window count this chunk
  // actually closes (carried tail included), i.e. the batch a forward pass will
  // see. Deriving windows from the chunk's own row count would undercount — a
  // 2-row chunk on a 9-row tail closes 2 windows but derives 0 — so the streaming
  // path charges the count it is about to send rather than the chunk length.
  void admitPart3Windows(std::size_t closedWindows) const;

  // Charges an already-resolved effective batch dimension.
  void admitPart3Effective(std::size_t effectiveRows) const;

  // Builds dense inputs from `matrix`, runs the core session, parses the output
  // and records stage timings, RSS deltas and the fixed-slot observation estimate.
  // `outputRows` is the model output batch axis: row count for regular tasks,
  // window count for forecasting (§16.4).
  // `outputOverride` replaces the schema output binding for this run only (a
  // recursive step reads a one-column output while the schema declares H).
  std::vector<Prediction> runFeatureMatrix(
      const FeatureMatrix& matrix, std::size_t outputRows,
      std::chrono::steady_clock::time_point featureStart,
      const platform::ProcessMemory& memBeforeFeature, std::size_t estimateRows,
      const schema::OutputBinding* outputOverride = nullptr) const;

  // Resolves the forecasting timeColumn and rejects a sequence that is not
  // non-decreasing; windows follow the declared time order, not row arrival order.
  // `futureRows` (recursive only) must keep the order going after the series.
  void validateForecastingOrder(const RawTable& rows, const RawTable* futureRows = nullptr) const;

  // One ordered series through the forecasting path: window admission, feature
  // derivation, forward run. Grouped schemas split their table and call this once
  // per series; a recursive schema takes the `runForecastRecursive` branch.
  std::vector<Prediction> runForecastSeries(const RawTable& rows,
                                            const RawTable* futureRows) const;

  // §16.4.4 recursive multi-step: H forwards, each re-deriving the features over
  // the series so far, with every produced step written back into the feedback
  // column and the horizon covariates taken from `futureRows`.
  std::vector<Prediction> runForecastRecursive(const RawTable& rows,
                                               const RawTable* futureRows) const;

  // §16.4.6 multi-series grouping: splits `rows` on the sequence column, runs one
  // series per group in first-appearance order and tags each prediction.
  std::vector<Prediction> runForecastGrouped(const RawTable& rows,
                                             const RawTable* futureRows) const;

  struct ForecastStream {
    RawTable buffer;             // retained rows; `bufferStart` is row 0's global index
    std::size_t bufferStart = 0;
    std::size_t totalRows = 0;   // rows fed since the stream went cold
    std::size_t nextWindow = 0;  // windows already emitted
    // Last accepted timeColumn ordinal, so the chunk feed is held to the same
    // non-decreasing rule the one-shot path applies to the whole series. Each
    // series carries its own, since groups interleave freely across chunks.
    bool hasLastOrdinal = false;
    long long lastOrdinal = 0;
    // Operator-level incremental mode (forecastStreamLookback() == 0): every
    // per-row feature value is computed once by a streaming feature engine and
    // kept here, so a window slice reads carried values instead of recomputing a
    // raw tail. cumsum / prefix share stay correct across chunks because their
    // running state lives in that engine, not in the retained rows.
    std::unique_ptr<engine::StreamingFeatureEngine> featureStream;
    engine::FeatureMatrix featureRows;  // rows [featureStartRow, +rowCount())
    std::size_t featureStartRow = 0;
  };

  // §16.4.9 streaming forecasting entry: splits the chunk by sequence ID (§16.4.11)
  // and runs one per-series chunk step per group. Returns the predictions for the
  // newly closed windows, tagged with their series ID when the schema is grouped.
  //
  // Transactional: every group is processed on its own draft stream and committed
  // only after all groups finished (and after the forward pass of each succeeded).
  // A throw leaves the durable streams exactly as they were — no advanced cursor,
  // no appended tail, and no empty stream left behind for an unseen ID — so the
  // caller can retry the same chunk.
  std::vector<Prediction> processForecastChunk(const RawTable& rows);

  // One series' share of a chunk over a *draft* stream: retains the raw tail or
  // carries resolved feature rows (per `forecastStreamLookback()`), emits the
  // windows this chunk completed, and mutates nothing but `stream`. `id` is empty
  // on a non-grouped schema.
  std::vector<Prediction> processForecastSeriesChunk(const std::string& id, const RawTable& rows,
                                                     std::size_t lookback,
                                                     ForecastStream& stream);

  // Lookback rows the retained tail must keep ahead of the next window start;
  // throws ConfigInvalid when the schema cannot run on the chunked path.
  std::size_t forecastStreamLookback() const;

  // Deep copy of a carried stream for a transactional draft: the incremental
  // feature engine holds the running cumsum / rolling / prefix-share state, so a
  // draft must copy it rather than share it.
  static ForecastStream cloneStream(const ForecastStream& source);

  LoadedModelSession model_;
  schema::TabularSchema schema_;
  schema::Manifest manifest_;
  ResolvedContract contract_;
  std::unordered_map<std::string, engine::VocabLookup> vocabs_;
  std::shared_ptr<engine::ITimezoneProvider> tzProvider_;
  mutable StageNanos lastStage_;
  mutable StageRssDelta lastRss_{};
  mutable FeatureFixedEstimate lastFixed_{};
  // Capacity tier selecting the static admission-cap group; mid-tier by default.
  MemoryTier tier_ = kDefaultTier;
  // Streaming state machine, lazily built on the first `processChunk`; released
  // with the one-shot resources on `unload()`.
  std::unique_ptr<engine::StreamingFeatureEngine> streamEngine_;
  std::unordered_map<std::string, ForecastStream> forecastStreams_;
  // First-appearance order of the live streams, so `resetStream()` and the
  // resident report walk them deterministically.
  std::vector<std::string> forecastStreamOrder_;
};

}  // namespace nitro::onnx::tabular::engine
