#pragma once

#include <cstddef>
#include <limits>
#include <string>
#include <vector>

#include "calendar.hpp"
#include "schema/tabular_schema.hpp"

namespace nitro::onnx::tabular::engine {

namespace schema = ::nitro::onnx::tabular::schema;

// Fail-closed safeguard against an out-of-control batch, not a performance or
// capacity commitment. The production threshold is still pending the §15.1
// on-device memory/latency baseline; this placeholder sits well above the 100k
// baseline scale so it does not block the benchmark runs.
constexpr std::size_t kMaxBatchRows = 1'000'000;

// History is a reference context prepended to the batch for window / period /
// share matching; it is admitted under the same combined row ceiling as the
// predict rows, and also has this independent upper bound. Placeholder pending
// the on-device baseline.
constexpr std::size_t kMaxHistoryRows = kMaxBatchRows;

// §16.2 streaming session: total distinct grouping-key slots carried across
// chunks (cumsum + rolling + prefix-share maps, all features). A high-cardinality
// groupBy (user/device id) grows these slots without bound; an existing slot is
// reused, a new one is counted against this placeholder ceiling. Reaching it
// fails closed with BatchTooLarge rather than evicting old keys (eviction would
// break running totals, windows and prefix denominators for returning groups).
// Per-slot static footprint (64-bit, short SSO key ≤22 chars, no char heap):
// node 64/88/72 B (cumsum/rolling/prefix) + 8 B bucket amortization = 72/96/80 B;
// a key over 22 chars adds its char bytes plus a heap-block overhead. Rolling
// window samples are bounded separately (≤ window size). At 250k slots the
// entry body stays roughly 24–44 MB resident; this is an order-of-magnitude
// estimate, the on-device bionic footprint and headroom are calibrated against
// the lowest-tier baseline (§15.1.1), not pinned here. Placeholder pending that
// baseline; not a calibrated memory ceiling.
constexpr std::size_t kMaxStreamGroupEntries = 250'000;

// True when a new group slot may be added to the streaming session without
// reaching the entry ceiling. An existing slot is reused and is not counted.
inline bool streamEntryWithinLimit(std::size_t currentEntries) noexcept {
  return currentEntries < kMaxStreamGroupEntries;
}

// True when the requested row count is within the safeguard limit. An empty
// batch is admitted here and rejected separately as BATCH_EMPTY.
inline bool batchWithinLimit(std::size_t rowCount) noexcept {
  return rowCount <= kMaxBatchRows;
}

// §16 memory budget, part ① (input data only): the total float32 elements /
// bytes the dense input tensors would occupy, summed across every binding.
// FeatureEngine intermediates, ORT scratch and the result buffers are NOT
// estimated here; they remain deferred (§16). The totals below are fail-closed
// placeholder caps, not a calibrated on-device memory ceiling; the production
// threshold is set after wider-feature and multi-binding coverage.
constexpr std::size_t kMaxInputElementsTotal = std::size_t(2) << 28;
constexpr std::size_t kMaxInputBytesTotal = kMaxInputElementsTotal * sizeof(float);

// Part ④ (native result doubles) has its own byte ceiling, independent of the
// input tensor cap: a wide-classifier probability array can be large even when
// the dense input stays small. These are fail-closed placeholder caps, not a
// calibrated on-device memory ceiling; the production thresholds are set after
// the §15.1.1 wider-feature / multi-class coverage.
constexpr std::size_t kMaxResultBytesTotal = std::size_t(1) << 30;  // 1 GiB
constexpr std::size_t kMaxCombinedBytesTotal = kMaxInputBytesTotal + kMaxResultBytesTotal;

// Estimates the dense input tensor bytes for `rowCount` rows across `bindings`.
// Returns false when any per-binding element product overflows, or the summed
// elements / bytes exceed the placeholder total caps. A binding with an empty
// column list contributes nothing here; the empty-binding contract rejection
// stays in the binder / contract layer. On success, `bytesOut` receives the
// estimated input bytes (part ① only).
inline bool inputWithinLimit(std::size_t rowCount,
                             const std::vector<schema::InputBinding>& bindings,
                             std::size_t* bytesOut) {
  std::size_t totalElements = 0;
  for (const auto& binding : bindings) {
    const std::size_t featureCount = binding.columns.size();
    if (featureCount == 0 || rowCount == 0) {
      continue;
    }
    if (rowCount > std::numeric_limits<std::size_t>::max() / featureCount) {
      return false;
    }
    const std::size_t elements = rowCount * featureCount;
    if (elements > kMaxInputElementsTotal) {
      return false;
    }
    if (totalElements > kMaxInputElementsTotal - elements) {
      return false;
    }
    totalElements += elements;
  }
  if (totalElements > kMaxInputElementsTotal) {
    return false;
  }
  const std::size_t totalBytes = totalElements * sizeof(float);
  if (totalBytes > kMaxInputBytesTotal) {
    return false;
  }
  if (bytesOut != nullptr) {
    *bytesOut = totalBytes;
  }
  return true;
}

// §16 budget part ④ (result objects only): doubles held per result row in the
// native prediction vector. Label strings and the JS-side marshaled object are
// not counted; ORT output-tensor scratch and runtime temps are part ③ and stay
// deferred.
inline std::size_t resultDoubleWidth(const schema::OutputBinding& output) noexcept {
  if (output.task == schema::Task::Regression) {
    return 1;
  }
  if (output.positiveClassIndex.has_value()) {
    return 2;  // binary: two-class probability pair
  }
  return output.labels.empty() ? 1 : output.labels.size();
}

// Upper-bound native result bytes for `rowCount` rows. Returns false on either
// product overflow (rows × width, or elements × sizeof(double)) or when the
// estimated result bytes exceed the independent part ④ cap. The result width
// is static from the schema.
inline bool resultWithinLimit(std::size_t rowCount,
                              const schema::OutputBinding& output,
                              std::size_t* bytesOut) {
  const std::size_t width = resultDoubleWidth(output);
  if (rowCount == 0 || width == 0) {
    if (bytesOut != nullptr) *bytesOut = 0;
    return true;
  }
  if (rowCount > std::numeric_limits<std::size_t>::max() / width) {
    return false;
  }
  const std::size_t elements = rowCount * width;
  if (elements > std::numeric_limits<std::size_t>::max() / sizeof(double)) {
    return false;
  }
  const std::size_t resultBytes = elements * sizeof(double);
  if (resultBytes > kMaxResultBytesTotal) {
    return false;
  }
  if (bytesOut != nullptr) {
    *bytesOut = resultBytes;
  }
  return true;
}

// Combined admission estimate: part ① input tensors + part ④ native result
// doubles, with a summed byte ceiling on top of the per-part caps. ORT scratch,
// FeatureEngine intermediates, label strings and JS marshaling are not included.
// Returns false on any overflow or cap violation.
inline bool batchWithinBudget(std::size_t rowCount,
                              const schema::TabularSchema& schema,
                              std::size_t* bytesOut) {
  std::size_t inputBytes = 0;
  std::size_t resultBytes = 0;
  if (!inputWithinLimit(rowCount, schema.inputs, &inputBytes)) {
    return false;
  }
  if (!resultWithinLimit(rowCount, schema.output, &resultBytes)) {
    return false;
  }
  if (inputBytes > std::numeric_limits<std::size_t>::max() - resultBytes) {
    return false;
  }
  const std::size_t totalBytes = inputBytes + resultBytes;
  if (totalBytes > kMaxCombinedBytesTotal) {
    return false;
  }
  if (bytesOut != nullptr) {
    *bytesOut = totalBytes;
  }
  return true;
}

// Fixed-width feature-engine slots derivable statically from the schema. This is
// an observation-only upper bound for the static slots only, NOT an admission
// cap and NOT a whole-FeatureEngine memory upper bound. Explicitly excluded
// (cannot be reliably estimated statically): ORT output tensors and run scratch
// (part ③), JS-side marshaled objects, the raw input cells / label strings, and
// the runtime-sized candidate buffers for duration windows, period / nearest
// matching.
//
// `groupKeyBytes` is a fixed-coefficient conservative estimate for the grouping
// / row-key strings and their hash-table slots: key content is variable-length,
// so each part is charged a fixed character ceiling and each slot a fixed node
// overhead. It is an over-estimate, not a precise upper bound; see the design
// §16 budget notes.
struct FeatureFixedEstimate {
  std::size_t matrixBytes;   // internal N×F resolved doubles
  std::size_t auxBytes;      // N×W fixed-width per-row slots
  std::size_t windowBytes;   // rolling window samples
  std::size_t groupKeyBytes; // grouping / row-key strings + hash slots (fixed coefficient)
  std::size_t copyBytes;     // output matrix copy rows×F doubles
  std::size_t groupIndexBytes; // grouping member index vectors (N×size_t)
  std::size_t denomBytes;    // share denominator map G≤N doubles
  std::size_t totalBytes;
};

// Per-part conservative character ceiling for a grouping/row-key string part.
constexpr std::size_t kKeyPartChars = 64;
// Fixed overhead amortized per key slot (std::string object + hash node) beyond
// the charged character bytes.
constexpr std::size_t kKeySlotOverhead = 48;

inline bool isBatchLevelOp(const std::string& op) {
  return op == "share" || op.rfind("rolling_", 0) == 0 || op == "cumsum" ||
         op == "trend_slope" || op == "yoy" || op == "mom";
}

// Static-slot estimate for the fixed-width part of part ②. Sizes map to the
// in-engine slots: a batch-level feature carries a rank index, an optional source
// value, a missing flag and a resolved date; a rows-kind rolling window holds
// { pos, value } samples. The output matrix copy, grouping member index vectors
// and share denominator map are added at fixed coefficients. Duration / period /
// nearest candidate buffers are not statically sized and are excluded (see
// FeatureFixedEstimate notes). The estimate is conservative where a slot is
// wider than its payload, and it is not a whole-FeatureEngine upper bound.
//
// Part ③ (ORT input/output tensors and run scratch) cannot be bounded statically
// here: it depends on the model topology, per-op shapes, the EP and the ORT
// thread pool, none of which the tabular layer sees at admission time. Part ③
// coverage relies on an offline model-package graph analysis (separate toolchain)
// or on-device RSS baselines (the feature/tensor/run segment RSS deltas already
// exported), not on a static coefficient here. The admission gate stays part ①
// + ④; this estimate is observation-only.
inline FeatureFixedEstimate estimateFixedFeatureBytes(std::size_t rowCount,
                                                     const schema::TabularSchema& schema) {
  const std::size_t f = schema.continuous.size() + schema.categorical.size();
  std::size_t w = 0;
  std::size_t windowSamples = 0;
  for (const auto& feature : schema.continuous) {
    if (!isBatchLevelOp(feature.op)) continue;
    ++w;
    // Only a rows-kind window has a statically known sample count. A duration
    // window's candidate set is decided by the date range at runtime, and
    // period / nearest candidates are likewise not derivable from `window->size`;
    // their temporary space stays excluded from this static estimate.
    if (feature.op.rfind("rolling_", 0) == 0 && feature.window &&
        feature.window->kind == schema::WindowKind::Rows) {
      windowSamples += static_cast<std::size_t>(feature.window->size);
    }
  }

  const std::size_t auxPerRow = sizeof(std::size_t) + sizeof(double) + sizeof(bool) +
                                sizeof(CalendarDate);
  const std::size_t windowPerSample = sizeof(std::size_t) + sizeof(double);

  // Grouping / row-key strings: count the key slots and character parts per row.
  // Only explicit groupBy columns are counted; a grouping without groupBy carries
  // no string key.
  const schema::GroupingSpec emptyGrouping;
  std::size_t groupFeatureSlots = 0;
  std::size_t groupKeyParts = 0;
  std::size_t shareFeatureSlots = 0;
  auto countGrouping = [&](const schema::GroupingSpec* grouping) {
    if (grouping && grouping->groupBy && !grouping->groupBy->empty()) {
      ++groupFeatureSlots;
      groupKeyParts += grouping->groupBy->size();
    }
  };
  for (const auto& feature : schema.continuous) {
    countGrouping(feature.grouping ? &*feature.grouping : &emptyGrouping);
    countGrouping(feature.match ? &feature.match->grouping : &emptyGrouping);
    if (feature.op == "share") {
      ++shareFeatureSlots;
    }
  }
  if (schema.rowKey) {
    ++groupFeatureSlots;
    ++groupKeyParts;
  }

  auto checkedMul = [](std::size_t a, std::size_t b) -> std::size_t {
    if (a == 0 || b == 0) return 0;
    if (a > std::numeric_limits<std::size_t>::max() / b) {
      return std::numeric_limits<std::size_t>::max();
    }
    return a * b;
  };

  FeatureFixedEstimate est{};
  est.matrixBytes = checkedMul(checkedMul(rowCount, f), sizeof(double));
  est.auxBytes = checkedMul(checkedMul(rowCount, w), auxPerRow);
  est.windowBytes = checkedMul(windowSamples, windowPerSample);
  est.groupKeyBytes = checkedMul(rowCount, groupFeatureSlots) * kKeySlotOverhead +
                      checkedMul(rowCount, groupKeyParts) * kKeyPartChars;
  // Output matrix copy: the engine materializes a rows×F result matrix after the
  // combined internal matrix; the two coexist until compute returns. Charged at
  // the combined row count, a conservative over-estimate.
  est.copyBytes = checkedMul(rowCount, f) * sizeof(double);
  // Grouping member index vectors: the per-group index vectors total at most N
  // entries. Charged once per batch when any grouping feature is present.
  est.groupIndexBytes = groupFeatureSlots > 0 ? checkedMul(rowCount, sizeof(std::size_t)) : 0;
  // Share denominator map: at most one aggregate double per group, G≤N. Charged
  // once per batch when any share feature is present.
  est.denomBytes = shareFeatureSlots > 0 ? checkedMul(rowCount, sizeof(double)) : 0;
  if (est.matrixBytes == std::numeric_limits<std::size_t>::max() ||
      est.auxBytes == std::numeric_limits<std::size_t>::max() ||
      est.windowBytes == std::numeric_limits<std::size_t>::max() ||
      est.groupKeyBytes == std::numeric_limits<std::size_t>::max() ||
      est.copyBytes == std::numeric_limits<std::size_t>::max() ||
      est.groupIndexBytes == std::numeric_limits<std::size_t>::max() ||
      est.denomBytes == std::numeric_limits<std::size_t>::max() ||
      est.matrixBytes > std::numeric_limits<std::size_t>::max() - est.auxBytes ||
      est.matrixBytes + est.auxBytes > std::numeric_limits<std::size_t>::max() - est.windowBytes ||
      est.matrixBytes + est.auxBytes + est.windowBytes >
          std::numeric_limits<std::size_t>::max() - est.groupKeyBytes ||
      est.matrixBytes + est.auxBytes + est.windowBytes + est.groupKeyBytes >
          std::numeric_limits<std::size_t>::max() - est.copyBytes ||
      est.matrixBytes + est.auxBytes + est.windowBytes + est.groupKeyBytes + est.copyBytes >
          std::numeric_limits<std::size_t>::max() - est.groupIndexBytes ||
      est.matrixBytes + est.auxBytes + est.windowBytes + est.groupKeyBytes + est.copyBytes +
              est.groupIndexBytes >
          std::numeric_limits<std::size_t>::max() - est.denomBytes) {
    est.matrixBytes = est.auxBytes = est.windowBytes = est.groupKeyBytes = est.copyBytes =
        est.groupIndexBytes = est.denomBytes = est.totalBytes =
            std::numeric_limits<std::size_t>::max();
    return est;
  }
  est.totalBytes = est.matrixBytes + est.auxBytes + est.windowBytes + est.groupKeyBytes +
                   est.copyBytes + est.groupIndexBytes + est.denomBytes;
  return est;
}

}  // namespace nitro::onnx::tabular::engine
