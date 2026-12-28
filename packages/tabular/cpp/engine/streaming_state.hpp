#pragma once

#include <deque>
#include <limits>
#include <optional>
#include <string>
#include <unordered_map>

namespace nitro::onnx::tabular::engine {

// §16.2 incremental state carried across chunks. The one-shot `FeatureEngine`
// rebuilds every rolling / cumulative / prefix aggregate inside a single batch;
// the streaming path keeps these bounded aggregates in a session-held
// `StreamState` so a later chunk can continue from where the previous one
// stopped. Batch-closure aggregates (batch share, period alignment, duration
// window, time-axis slope) are not stored here: they are rejected by the
// streaming gate before this state is ever used.

// cumsum: running sum and the last period-reset key, per group.
struct CumSumState {
  double running = 0.0;
  bool hasRunning = false;
  std::optional<long long> prevKey;
};

// One retained rolling-window sample. `ordinal` is the group-integer arrival
// rank, carried across chunks so the trailing-window eviction stays stable.
struct RollingSample {
  long long ordinal;
  double value;
};

// rows-kind rolling window: the trailing retained samples for one group. The
// window keeps at most `size` records; aggregation is recomputed over the
// retained bounded sample list (correctness-first; the two-stack Welford /
// monotonic deque fast paths are a later optimization).
struct RollingState {
  std::deque<RollingSample> samples;
  // Next group-integer arrival rank, carried across chunks.
  long long nextOrdinal = 0;
};

// prefix-share denominator: accumulated numerator participants for one group.
// Prefix participants only accumulate (never leave), so the running max / min
// stay valid without eviction. `hasMissing` tracks a missing participant for
// the propagate policy.
struct PrefixShareState {
  double sum = 0.0;
  int count = 0;
  double max = -std::numeric_limits<double>::infinity();
  double min = std::numeric_limits<double>::infinity();
  bool hasMissing = false;
};

// Per-feature group states, keyed by the serialized grouping key (empty string
// when the whole table is one sequence).
struct FeatureStreamState {
  std::unordered_map<std::string, CumSumState> cumsum;
  std::unordered_map<std::string, RollingState> rolling;
  std::unordered_map<std::string, PrefixShareState> prefix;
};

// Session-held stream state: feature name -> group incremental state. Owned by
// the streaming engine and reset together with the stream.
struct StreamState {
  std::unordered_map<std::string, FeatureStreamState> features;
  // Distinct grouping-key slots carried across all maps / features; guarded
  // against the streaming session entry ceiling (kMaxStreamGroupEntries).
  std::size_t entryCount = 0;
};

}  // namespace nitro::onnx::tabular::engine
