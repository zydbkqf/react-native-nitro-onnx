#pragma once

#include <optional>
#include <unordered_map>
#include <vector>

#include "engine/batch_limit.hpp"
#include "engine/binder.hpp"
#include "engine/calendar.hpp"
#include "engine/streaming_state.hpp"
#include "engine/vocab_lookup.hpp"
#include "schema/tabular_schema.hpp"

namespace nitro::onnx::tabular::engine {

// Resolves the schema's continuous and categorical features for one batch. Raw
// rows hold boundary cells; the engine parses them, applies the supported
// single-row operators, fills missing values per the feature-level MissingSpec,
// encodes categorical cells through the loaded vocabularies, and emits one
// FeatureMatrix per batch. The binder only maps the resolved rows onto inputs.
class FeatureEngine {
 public:
  FeatureEngine(const schema::TabularSchema& schema,
                const std::unordered_map<std::string, engine::VocabLookup>& vocabs,
                const engine::ITimezoneProvider* tz = nullptr,
                bool usesFutureRows = false);

  // Resolves features for `rows`. Optional `history` rows are prepended to the
  // batch for window / period / share candidate matching (§6.7, §6.4.2);
  // feature rows are returned for `rows` only.
  FeatureMatrix compute(const RawTable& rows,
                        const RawTable* history = nullptr) const;

 private:
  const schema::TabularSchema& schema_;
  const std::unordered_map<std::string, engine::VocabLookup>& vocabs_;
  const engine::ITimezoneProvider& tz_;
  // §12.2: when true, `nearest` period matching may draw on later sibling rows;
  // otherwise candidates are restricted to the target row's past.
  bool usesFutureRows_ = false;
  // Continuous + categorical feature names in load order; index_ maps each name
  // to its column slot in the FeatureMatrix.
  std::vector<std::string> names_;
  std::unordered_map<std::string, std::size_t> index_;
};

// §16.2 streaming counterpart of `FeatureEngine`. The one-shot `compute` keeps
// every batch aggregate local; this engine keeps the bounded incremental
// aggregates (rows-kind rolling, cumsum, prefix share) in a session-held
// `StreamState` across chunks. Rows arrive in the order they must be processed;
// the engine does not re-sort across chunks. Schemas that contain a
// BatchClosure feature are rejected at construction (see `classifyStreaming`).
class StreamingFeatureEngine {
 public:
  StreamingFeatureEngine(const schema::TabularSchema& schema,
                         const std::unordered_map<std::string, engine::VocabLookup>& vocabs,
                         const engine::ITimezoneProvider* tz = nullptr,
                         [[maybe_unused]] bool usesFutureRows = false,
                         const BatchLimits& limits = kDefaultLimits);

  // Feeds one chunk in arrival order; returns the feature matrix for this chunk
  // only. The incremental pass runs against a copied draft of the carried state;
  // the durable state advances only after `commitDraft()` succeeds. If this chunk
  // fails after this returns, the draft is discarded and the durable state stays
  // put, so the same chunk can be retried without double-counting.
  FeatureMatrix processChunk(const RawTable& rows);

  // Promotes the pending draft produced by the last `processChunk` into the
  // durable carried state. No-op when there is no pending draft.
  void commitDraft();

  // Drops all carried incremental state; the next chunk starts cold.
  void resetStream();

  const StreamState& state() const { return state_; }

 private:
  const schema::TabularSchema& schema_;
  const std::unordered_map<std::string, engine::VocabLookup>& vocabs_;
  const engine::ITimezoneProvider& tz_;
  const BatchLimits& limits_;
  std::vector<std::string> names_;
  std::unordered_map<std::string, std::size_t> index_;
  StreamState state_;
  // Uncommitted copy drafted by the most recent `processChunk`; handed to
  // `state_` only on `commitDraft()`, otherwise dropped on the next chunk / reset.
  std::optional<StreamState> draft_;
  // Resolves the stateless single-row operators and categorical encoding for one
  // chunk; batch-level features are skipped here and handled by the incremental pass.
  void resolveChunkRows(const RawTable& rows, FeatureMatrix& matrix);
  // Incremental pass over the chunk in arrival order, reading from and writing
  // the carried draft state.
  void applyStreamingIncremental(const RawTable& rows, FeatureMatrix& matrix,
                                 StreamState& draft);
};

}  // namespace nitro::onnx::tabular::engine
