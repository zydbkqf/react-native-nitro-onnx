#pragma once

#include <string>
#include <vector>

#include "schema/tabular_schema.hpp"

namespace nitro::onnx::tabular::engine {

// §16.2 streaming gate. A chunked pipeline splits the row stream into chunks
// fed to the engine one at a time; this static classifier decides, per feature,
// whether a feature can run on that path without cross-chunk state.
//
//   - Stateless: the feature reads only the current row (plus training-time
//     constants declared on the schema); it runs chunked with no carried state.
//   - IncrementalState: a bounded rolling / cumulative / prefix feature whose
//     result needs a small window or running aggregate carried across chunk
//     boundaries. It is streamable in principle but requires the deferred
//     incremental state machine; the current one-shot `compute` cannot retain it.
//   - BatchClosure: the feature needs the whole sequence or a closed group to
//     close over (batch share, period alignment, duration interval, time-axis
//     slope, global ordering). A pure chunked feed cannot satisfy it; it must
//     keep the whole batch or be rejected by the chunk path.
enum class StreamingKind { Stateless, IncrementalState, BatchClosure };

struct StreamingFeature {
  std::string name;
  StreamingKind kind;
  // Machine-readable category when kind == BatchClosure; empty otherwise.
  std::string reason;
};

struct StreamingPolicy {
  std::vector<StreamingFeature> features;
  // Every continuous / categorical feature is Stateless: the chunked path can
  // run the schema as-is, with no carried state.
  bool chunkDirectlyRunable = true;
  // At least one feature needs an incremental state carried across chunks.
  bool hasIncrementalState = false;
  // At least one feature cannot run on a chunked feed and must stay batch.
  bool hasBatchClosure = false;
};

// Classifies the schema's continuous features; categorical vocab lookups are
// stateless by construction. Pure logic, no ORT dependency.
inline StreamingPolicy classifyStreaming(const schema::TabularSchema& schema) {
  StreamingPolicy policy;

  auto classify = [](const schema::ContinuousFeature& f) -> StreamingFeature {
    if (f.op == "share") {
      const auto scope = f.scope.value_or(schema::ShareScope::Batch);
      if (scope == schema::ShareScope::Batch) {
        return {f.name, StreamingKind::BatchClosure, "share_batch"};
      }
      if (scope == schema::ShareScope::Prefix) {
        return {f.name, StreamingKind::IncrementalState, "share_prefix"};
      }
      return {f.name, StreamingKind::Stateless, {}};  // history_and_self
    }
    if (f.op == "yoy" || f.op == "mom") {
      return {f.name, StreamingKind::BatchClosure, "period_align"};
    }
    // §16.4.1 lag reads k positions back in the ordered sequence; a chunk feed
    // would need a carried tail of k rows and the whole series to be ordered.
    if (f.op == "lag") {
      return {f.name, StreamingKind::BatchClosure, "sequence_lag"};
    }
    if (f.op == "trend_slope") {
      if (f.slopeAxis.value_or(schema::SlopeAxis::Index) == schema::SlopeAxis::Time) {
        return {f.name, StreamingKind::BatchClosure, "time_axis_slope"};
      }
      return {f.name, StreamingKind::IncrementalState, "index_slope"};
    }
    if (f.op.rfind("rolling_", 0) == 0) {
      if (f.window && f.window->kind == schema::WindowKind::Duration) {
        return {f.name, StreamingKind::BatchClosure, "duration_window"};
      }
      return {f.name, StreamingKind::IncrementalState, "rolling_window"};
    }
    if (f.op == "cumsum") {
      return {f.name, StreamingKind::IncrementalState, "cumsum"};
    }
    // raw / difference / ratio / unit_price / time_component and transforms
    // consume only the current row and schema training-time constants.
    return {f.name, StreamingKind::Stateless, {}};
  };

  for (const auto& f : schema.continuous) {
    const StreamingFeature entry = classify(f);
    policy.features.push_back(entry);
    if (entry.kind == StreamingKind::IncrementalState) policy.hasIncrementalState = true;
    if (entry.kind == StreamingKind::BatchClosure) policy.hasBatchClosure = true;
    if (entry.kind != StreamingKind::Stateless) policy.chunkDirectlyRunable = false;
  }

  return policy;
}

}  // namespace nitro::onnx::tabular::engine
