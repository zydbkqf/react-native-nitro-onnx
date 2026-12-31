#pragma once

#include <cstddef>
#include <limits>
#include <string>
#include <vector>

#include "calendar.hpp"
#include "forecast.hpp"
#include "schema/tabular_schema.hpp"
#include "streaming_state.hpp"

namespace nitro::onnx::tabular::engine {

namespace schema = ::nitro::onnx::tabular::schema;

// Safe product of two size_t factors: returns false on overflow and leaves `out`
// untouched; a zero factor yields a zero product. Kept shared so every capacity
// estimate multiplies without relying on upstream integer ranges for arithmetic
// safety.
inline bool checkedMul(std::size_t a, std::size_t b, std::size_t& out) noexcept {
  if (a == 0 || b == 0) {
    out = 0;
    return true;
  }
  if (a > std::numeric_limits<std::size_t>::max() / b) {
    return false;
  }
  out = a * b;
  return true;
}

// Safe sum of two size_t terms: returns false on overflow and leaves `out`
// untouched. Shared so capacity estimates add without wrapping into a value
// that fails to look like a sentinel.
inline bool checkedAdd(std::size_t a, std::size_t b, std::size_t& out) noexcept {
  if (a > std::numeric_limits<std::size_t>::max() - b) {
    return false;
  }
  out = a + b;
  return true;
}

// §11.4 capacity tiers. Tiers are chosen statically during baseline calibration;
// at runtime the session only picks a constant group, it does not derive the cap
// from live available memory (available bytes fluctuate with load and part ③ ORT
// scratch cannot be bounded statically). The real per-tier numbers are back-
// derived from the per-part byte coefficients and the per-device budget
// (available memory − resident baseline − headroom), never from a crash point.
//
// Tier → device memory mapping is a calibration reference initial value, not a
// runtime probe: Low ≤ ~4 GB total RAM (k62v1 3.96 GB, the measured lowest-end
// target), Mid ~4–8 GB (no device baseline yet, boundaries pending calibration),
// High > ~8 GB (iolite 11.67 GB measured). The caller supplies the tier at load
// time; there is no MemTotal→tier mapping on the admission path.
enum class MemoryTier { Low, Mid, High };

// Per-tier static admission caps. The row / byte caps stay placeholders pending
// the §15.1.1 baseline; the three tiers currently carry the same values so the
// safeguard does not reject the already-measured workloads, and they must not be
// filled from a measured crash point. `maxStreamGroupEntries` is the exception:
// it is now back-derived from measured resident cost (2026-12-31 sampling,
// §15.1.1) instead of a bare placeholder — see the tier table below.
//
// Part ③ (ORT tensors / run scratch) is carried as a fixed lump-sum reservation
// in BudgetRowCoefficients::lumpSumHeadroom (route b: per-tier lump-sum, no
// per-row static coefficient on this path). Route (a) — the offline graph
// toolchain — now exists: dev/tabular-tools/scratch_estimate.py reads the .onnx
// at packaging time, runs onnx shape inference over a concrete batch shape and
// takes the topological peak of the live-tensor set, giving a per-model bytes-per
// -row coefficient (wide64_reg 320 B/row predicts 76.3 MB at 250k rows against
// ~78 MB measured segment delta, 2% apart; see dev/tabular-part3-scratch.md).
// That coefficient is per model, not per schema (clf 64 B/row vs knn_clf
// 3216 B/row), so it cannot gate admission from the schema alone: the model
// package carries it in its manifest (`part3Estimate`, §11.4) and the gate below
// charges it against `maxPart3Bytes`. Models without it keep the old behaviour —
// absent means unknown, not zero. The row / element / result caps therefore stay
// placeholder until the per-device usable budget (LMK threshold is not
// independently calibrated; a crash point is only an acceptance upper bound) and
// a Mid-tier device baseline are in.
struct BatchLimits {
  std::size_t maxBatchRows;
  std::size_t maxHistoryRows;
  std::size_t maxInputElementsTotal;
  std::size_t maxResultBytesTotal;
  std::size_t maxStreamGroupEntries;
  // Part ③ ceiling for the manifest-carried model-level activation estimate.
  // PROVISIONAL POLICY, not a calibrated per-device budget: see the tier table.
  std::size_t maxPart3Bytes;
};

// Tier table. Row / element / result caps are the fail-closed placeholder
// baseline kept above the 100k benchmark scale; see the BatchLimits note above.
//
// `maxStreamGroupEntries` is measured, not extrapolated. Low-tier target (k62v1,
// 3.96 GB): 250,000 distinct cumsum groups with short keys cost +53–92 MB RSS
// (warm / cold process), peak process RSS 411 MB, no LMK. High-tier target
// (iolite, 11.67 GB): 500,000 groups cost +155 MB RSS, peak 493 MB, and the
// non-grouping control over the same 500k rows grows +235 MB by itself — the
// churn, not the state, dominates. Mid keeps the Low value: there is no Mid-tier
// device baseline yet, so it must stay fail-closed rather than be guessed.
//
// `maxPart3Bytes` is a PROVISIONAL part ③ ceiling derived from the measured
// activation-estimate cross-checks, not from a calibrated per-device budget:
//   - verified pass: 32 × 500k rows (wide_reg, part③ ≈ 96 MB) on both k62v1 and
//     iolite; 64 × 250k rows (wide64_reg, ≈ 76 MB) on iolite;
//   - known kill: 64 × 500k rows (≈ 152 MB) was LMK-recycled on iolite.
// A crash point is only an acceptance upper bound, so High stays below it with
// margin instead of being placed at it, and Low/Mid share one conservative value
// (no Mid device baseline). This gate is meant to stop the gross mismatches the
// schema-only caps cannot see (knn_clf 3216 B/row → 3067 MB of activations at the
// 1M-row cap, versus svc 24 B/row → 24 MB); it is NOT a device memory safety proof.
constexpr std::size_t kProvisionalLowPart3Bytes = std::size_t(96) << 20;
constexpr std::size_t kProvisionalHighPart3Bytes = std::size_t(128) << 20;
constexpr BatchLimits kLowLimits{1'000'000,
                                 1'000'000,
                                 std::size_t(2) << 28,
                                 std::size_t(1) << 30,
                                 250'000,
                                 kProvisionalLowPart3Bytes};
constexpr BatchLimits kMidLimits = kLowLimits;
constexpr BatchLimits kHighLimits{1'000'000,
                                  1'000'000,
                                  std::size_t(2) << 28,
                                  std::size_t(1) << 30,
                                  500'000,
                                  kProvisionalHighPart3Bytes};

constexpr const BatchLimits& limitsForTier(MemoryTier tier) noexcept {
  switch (tier) {
    case MemoryTier::Low: return kLowLimits;
    case MemoryTier::High: return kHighLimits;
    case MemoryTier::Mid:
    default: return kMidLimits;
  }
}

// Default tier when the load configuration omits `memoryTier`.
constexpr MemoryTier kDefaultTier = MemoryTier::Mid;
inline constexpr const BatchLimits& kDefaultLimits = limitsForTier(kDefaultTier);

// Backward-compatible global constants, sourced from the default tier so there is
// a single source of truth. New admission checks take a `const BatchLimits&`.
constexpr std::size_t kMaxBatchRows = kDefaultLimits.maxBatchRows;
constexpr std::size_t kMaxHistoryRows = kDefaultLimits.maxHistoryRows;
constexpr std::size_t kMaxStreamGroupEntries = kDefaultLimits.maxStreamGroupEntries;
constexpr std::size_t kMaxInputElementsTotal = kDefaultLimits.maxInputElementsTotal;
constexpr std::size_t kMaxInputBytesTotal = kMaxInputElementsTotal * sizeof(float);
constexpr std::size_t kMaxResultBytesTotal = kDefaultLimits.maxResultBytesTotal;
constexpr std::size_t kMaxCombinedBytesTotal = kMaxInputBytesTotal + kMaxResultBytesTotal;

// §16.2 streaming session: total distinct grouping-key slots carried across
// chunks (cumsum + rolling + prefix-share maps, all features). A high-cardinality
// groupBy (user/device id) grows these slots without bound; an existing slot is
// reused, a new one is counted against the ceiling. Reaching it fails closed with
// BatchTooLarge rather than evicting old keys (eviction would break running
// totals, windows and prefix denominators for returning groups).
inline bool streamEntryWithinLimit(std::size_t currentEntries,
                                   const BatchLimits& limits) noexcept {
  return currentEntries < limits.maxStreamGroupEntries;
}

inline bool streamEntryWithinLimit(std::size_t currentEntries) noexcept {
  return streamEntryWithinLimit(currentEntries, kDefaultLimits);
}

// True when the requested row count is within the safeguard limit. An empty
// batch is admitted here and rejected separately as BATCH_EMPTY.
inline bool batchWithinLimit(std::size_t rowCount, const BatchLimits& limits) noexcept {
  return rowCount <= limits.maxBatchRows;
}

inline bool batchWithinLimit(std::size_t rowCount) noexcept {
  return batchWithinLimit(rowCount, kDefaultLimits);
}

// Windows a forecasting input can form under the schema's windowing mode. Passthrough
// cuts non-overlapping blocks of L rows, so its slide is L regardless of `stride`;
// deriving it with `stride` would overcount and over-reject.
inline std::size_t forecastWindowCountForSchema(std::size_t totalRows,
                                               const schema::TabularSchema& schema) noexcept {
  const std::size_t historyLen = static_cast<std::size_t>(schema.windowLength);
  if (historyLen == 0 || totalRows < historyLen) {
    return 0;
  }
  if (schema.windowing == schema::TabularSchema::Windowing::Passthrough) {
    return totalRows / historyLen;
  }
  return forecastingWindowCount(totalRows, historyLen, static_cast<std::size_t>(schema.stride));
}

// §16 memory budget, part ① (input data only): the total float32 elements /
// bytes the dense input tensors would occupy, summed across every binding.
// FeatureEngine intermediates, ORT scratch and the result buffers are NOT
// estimated here; they remain deferred (§16).
inline bool inputWithinLimit(std::size_t rowCount,
                             const schema::TabularSchema& schema,
                             std::size_t* bytesOut,
                             const BatchLimits& limits) {
  // §16.4 forecasting runs over N windows of L positions each; the dense input
  // elements are N·L·F. Other tasks stay N·F.
  const bool forecasting = schema.task == schema::Task::Forecasting;
  const std::size_t historyLen = forecasting ? static_cast<std::size_t>(schema.windowLength) : 1;
  // Same window definition as the part ③ charge: passthrough slides by L, not by
  // `stride`, so the two budget items cannot disagree about one model's batch.
  const std::size_t windowCount =
      forecasting ? forecastWindowCountForSchema(rowCount, schema) : rowCount;
  std::size_t totalElements = 0;
  for (const auto& binding : schema.inputs) {
    const std::size_t featureCount = binding.columns.size();
    if (featureCount == 0 || windowCount == 0) {
      continue;
    }
    std::size_t elementsPerWindow;
    if (!checkedMul(historyLen, featureCount, elementsPerWindow)) {
      return false;
    }
    std::size_t elements;
    if (!checkedMul(windowCount, elementsPerWindow, elements)) {
      return false;
    }
    if (elements > limits.maxInputElementsTotal) {
      return false;
    }
    if (totalElements > limits.maxInputElementsTotal - elements) {
      return false;
    }
    totalElements += elements;
  }
  if (totalElements > limits.maxInputElementsTotal) {
    return false;
  }
  std::size_t totalBytes;
  if (!checkedMul(totalElements, sizeof(float), totalBytes)) {
    return false;
  }
  if (totalBytes > limits.maxInputElementsTotal * sizeof(float)) {
    return false;
  }
  if (bytesOut != nullptr) {
    *bytesOut = totalBytes;
  }
  return true;
}

inline bool inputWithinLimit(std::size_t rowCount,
                             const schema::TabularSchema& schema,
                             std::size_t* bytesOut) {
  return inputWithinLimit(rowCount, schema, bytesOut, kDefaultLimits);
}

// Two-dimensional estimate (legacy bindings-only path, regression / classification).
inline bool inputWithinLimit(std::size_t rowCount,
                             const std::vector<schema::InputBinding>& bindings,
                             std::size_t* bytesOut,
                             const BatchLimits& limits) {
  std::size_t totalElements = 0;
  for (const auto& binding : bindings) {
    const std::size_t featureCount = binding.columns.size();
    if (featureCount == 0 || rowCount == 0) continue;
    std::size_t elements;
    if (!checkedMul(rowCount, featureCount, elements)) return false;
    if (elements > limits.maxInputElementsTotal) return false;
    if (totalElements > limits.maxInputElementsTotal - elements) return false;
    totalElements += elements;
  }
  if (totalElements > limits.maxInputElementsTotal) return false;
  std::size_t totalBytes;
  if (!checkedMul(totalElements, sizeof(float), totalBytes)) return false;
  if (totalBytes > limits.maxInputElementsTotal * sizeof(float)) return false;
  if (bytesOut != nullptr) *bytesOut = totalBytes;
  return true;
}

inline bool inputWithinLimit(std::size_t rowCount,
                             const std::vector<schema::InputBinding>& bindings,
                             std::size_t* bytesOut) {
  return inputWithinLimit(rowCount, bindings, bytesOut, kDefaultLimits);
}

// §16 budget part ④ (result objects only): doubles held per result row in the
// native prediction vector. Label strings and the JS-side marshaled object are
// not counted; ORT output-tensor scratch and runtime temps are part ③ and stay
// deferred.
inline std::size_t resultDoubleWidth(const schema::OutputBinding& output) noexcept {
  if (output.task == schema::Task::Forecasting) {
    return static_cast<std::size_t>(output.horizon);
  }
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
                              std::size_t* bytesOut,
                              const BatchLimits& limits) {
  const std::size_t width = resultDoubleWidth(output);
  if (rowCount == 0 || width == 0) {
    if (bytesOut != nullptr) *bytesOut = 0;
    return true;
  }
  std::size_t elements;
  if (!checkedMul(rowCount, width, elements)) {
    return false;
  }
  std::size_t resultBytes;
  if (!checkedMul(elements, sizeof(double), resultBytes)) {
    return false;
  }
  if (resultBytes > limits.maxResultBytesTotal) {
    return false;
  }
  if (bytesOut != nullptr) {
    *bytesOut = resultBytes;
  }
  return true;
}

inline bool resultWithinLimit(std::size_t rowCount,
                              const schema::OutputBinding& output,
                              std::size_t* bytesOut) {
  return resultWithinLimit(rowCount, output, bytesOut, kDefaultLimits);
}

// Combined admission estimate: part ① input tensors + part ④ native result
// doubles, with a summed byte ceiling on top of the per-part caps. ORT scratch,
// FeatureEngine intermediates, label strings and JS marshaling are not included.
// Returns false on any overflow or cap violation.
//
// `inputRows` is the source sample/sequence count used to size part ①;
// `resultRows` is the count of native result objects used to size part ④. For
// forecasting these differ: the input is the T-length sequence (part ① derives
// N·L·F from T), while the result holds one vector per derived window (N·H).
inline bool batchWithinBudget(std::size_t inputRows, std::size_t resultRows,
                              const schema::TabularSchema& schema,
                              std::size_t* bytesOut,
                              const BatchLimits& limits) {
  std::size_t inputBytes = 0;
  std::size_t resultBytes = 0;
  if (!inputWithinLimit(inputRows, schema, &inputBytes, limits)) {
    return false;
  }
  if (!resultWithinLimit(resultRows, schema.output, &resultBytes, limits)) {
    return false;
  }
  std::size_t totalBytes;
  if (!checkedAdd(inputBytes, resultBytes, totalBytes)) {
    return false;
  }
  if (totalBytes > limits.maxInputElementsTotal * sizeof(float) + limits.maxResultBytesTotal) {
    return false;
  }
  if (bytesOut != nullptr) {
    *bytesOut = totalBytes;
  }
  return true;
}

// §16 budget part ③ (model-level activation estimate only). The effective batch
// dimension the coefficient multiplies is the batch axis ORT actually sees, which
// is not the caller's row count for every task:
//   - classification / regression / per-row tasks: the input row count;
//   - forecasting sequence layout: the derived window count N;
//   - forecasting per-step layout: N × windowLength (each window is L step rows);
//   - static-extent models: the exported batch K (the caller of this helper
//     overrides it, since the schema alone only carries "N").
// Effective batch dimension for a known window count (streaming forecasting). The
// chunk's own row count is not usable here in either direction: a chunk forms windows
// together with the carried tail, so deriving from it undercounts (2-row chunk on a
// 9-row tail closes 2 windows, derives 0) and the gate would pass unchecked work.
inline bool part3WindowEffectiveRows(std::size_t closedWindows,
                                     const schema::TabularSchema& schema,
                                     std::size_t& out) noexcept {
  if (schema.inputLayout == schema::TabularSchema::InputLayout::PerStep) {
    const std::size_t historyLen = static_cast<std::size_t>(schema.windowLength);
    if (historyLen == 0) {
      return false;
    }
    return checkedMul(closedWindows, historyLen, out);
  }
  out = closedWindows;
  return true;
}

// Part ③ charge for one streaming forecasting forward. A chunk that closes no window
// runs no forward at all, so it must charge nothing — including a static-extent model,
// which would otherwise be billed its whole fixed batch for a state-only advance.
struct Part3WindowCharge {
  bool charged = false;
  bool overflow = false;
  std::size_t effectiveRows = 0;
};

inline Part3WindowCharge part3StreamWindowCharge(std::size_t closedWindows,
                                                const schema::TabularSchema& schema,
                                                bool dynamicBatch,
                                                std::size_t fixedBatch) noexcept {
  Part3WindowCharge charge;
  if (closedWindows == 0) {
    return charge;
  }
  charge.charged = true;
  if (!dynamicBatch) {
    charge.effectiveRows = fixedBatch;
    return charge;
  }
  if (!part3WindowEffectiveRows(closedWindows, schema, charge.effectiveRows)) {
    charge.overflow = true;
  }
  return charge;
}

// Returns false when the derivation itself overflows.
inline bool part3EffectiveRows(std::size_t inputRows, const schema::TabularSchema& schema,
                               std::size_t& out) noexcept {
  if (schema.task != schema::Task::Forecasting) {
    out = inputRows;
    return true;
  }
  if (schema.windowLength <= 0) {
    return false;
  }
  return part3WindowEffectiveRows(forecastWindowCountForSchema(inputRows, schema), schema, out);
}

// Outcome of the part ③ gate. `estimated == false` means the manifest carried no
// coefficient: the pre-existing budget decision stands unchanged (unknown is not
// treated as zero, and no model is retroactively narrowed), and the diagnostic
// layer reports it as "no part ③ estimate".
struct Part3Admission {
  bool estimated = false;
  bool withinLimit = true;
  bool overflow = false;
  std::size_t bytes = 0;
};

// Charges the model-level activation estimate: peak ≈ fixedBytes + bytesPerRow ×
// effectiveRows, with both operations checked so a manifest that fits size_t can
// still not wrap into a small, passing number. Overflow fails closed.
//
// Scope reminder: this is the ONNX graph's live intermediate-tensor peak, not an
// upper bound on ORT run memory — kernel scratch, EP workspace, the thread pool,
// session-resident weights and tensors the shape inference could not resolve are
// outside the number.
inline Part3Admission part3Admission(std::size_t effectiveRows,
                                     const schema::Part3Estimate& estimate,
                                     const BatchLimits& limits) noexcept {
  Part3Admission result;
  if (!estimate.present) {
    return result;
  }
  result.estimated = true;
  std::size_t scaled = 0;
  std::size_t total = 0;
  if (!checkedMul(estimate.bytesPerRow, effectiveRows, scaled) ||
      !checkedAdd(estimate.fixedBytes, scaled, total)) {
    result.overflow = true;
    result.withinLimit = false;
    return result;
  }
  result.bytes = total;
  result.withinLimit = total <= limits.maxPart3Bytes;
  return result;
}

inline Part3Admission part3Admission(std::size_t effectiveRows,
                                     const schema::Part3Estimate& estimate) noexcept {
  return part3Admission(effectiveRows, estimate, kDefaultLimits);
}

// Legacy single-count overload: input and result rows are the same count
// (regression / classification row-per-sample path).
inline bool batchWithinBudget(std::size_t rowCount,
                              const schema::TabularSchema& schema,
                              std::size_t* bytesOut,
                              const BatchLimits& limits) {
  return batchWithinBudget(rowCount, rowCount, schema, bytesOut, limits);
}

inline bool batchWithinBudget(std::size_t inputRows, std::size_t resultRows,
                              const schema::TabularSchema& schema,
                              std::size_t* bytesOut) {
  return batchWithinBudget(inputRows, resultRows, schema, bytesOut, kDefaultLimits);
}

inline bool batchWithinBudget(std::size_t rowCount,
                              const schema::TabularSchema& schema,
                              std::size_t* bytesOut) {
  return batchWithinBudget(rowCount, rowCount, schema, bytesOut, kDefaultLimits);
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
// Session-resident entries (stream group maps / vocab map) additionally pay the
// malloc chunk header + size-class rounding and the hash bucket array, which the
// node-object term above does not cover. Both terms come from the 2026-12-31
// k62v1 + iolite resident sampling (§15.1.1): a short-key stream entry measured
// 205–217 B against a 144 B node+key+value sum, and the bucket amortization at
// 250k entries measured ~13–16 B/entry.
constexpr std::size_t kResidentAllocBytes = 48;
constexpr std::size_t kResidentBucketBytes = 16;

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

  FeatureFixedEstimate est{};
  bool ok = true;

  // Internal N×F resolved doubles.
  std::size_t matrixElems;
  ok = checkedMul(rowCount, f, matrixElems) &&
       checkedMul(matrixElems, sizeof(double), est.matrixBytes);
  // N×W fixed-width per-row slots.
  std::size_t auxRows;
  ok = ok && checkedMul(rowCount, w, auxRows) &&
       checkedMul(auxRows, auxPerRow, est.auxBytes);
  // Rolling window samples.
  ok = ok && checkedMul(windowSamples, windowPerSample, est.windowBytes);

  // Grouping / row-key strings: two terms, each multiplied twice, then added.
  if (ok) {
    std::size_t slotElems, partElems, slotBytes = 0, partBytes = 0;
    ok = checkedMul(rowCount, groupFeatureSlots, slotElems) &&
         checkedMul(slotElems, kKeySlotOverhead, slotBytes) &&
         checkedMul(rowCount, groupKeyParts, partElems) &&
         checkedMul(partElems, kKeyPartChars, partBytes) &&
         checkedAdd(slotBytes, partBytes, est.groupKeyBytes);
  }

  // Output matrix copy rows×F doubles.
  std::size_t copyElems;
  ok = ok && checkedMul(rowCount, f, copyElems) &&
       checkedMul(copyElems, sizeof(double), est.copyBytes);

  if (groupFeatureSlots > 0) {
    ok = ok && checkedMul(rowCount, sizeof(std::size_t), est.groupIndexBytes);
  } else {
    est.groupIndexBytes = 0;
  }
  if (shareFeatureSlots > 0) {
    ok = ok && checkedMul(rowCount, sizeof(double), est.denomBytes);
  } else {
    est.denomBytes = 0;
  }

  auto overflow = [&]() {
    est.matrixBytes = est.auxBytes = est.windowBytes = est.groupKeyBytes = est.copyBytes =
        est.groupIndexBytes = est.denomBytes = est.totalBytes =
            std::numeric_limits<std::size_t>::max();
  };
  if (!ok) {
    overflow();
    return est;
  }

  std::size_t total;
  ok = checkedAdd(est.matrixBytes, est.auxBytes, total) &&
       checkedAdd(total, est.windowBytes, total) &&
       checkedAdd(total, est.groupKeyBytes, total) &&
       checkedAdd(total, est.copyBytes, total) &&
       checkedAdd(total, est.groupIndexBytes, total) &&
       checkedAdd(total, est.denomBytes, est.totalBytes);
  if (!ok) {
    overflow();
  }
  return est;
}

// §11.4 offline calibration helper. NOT on the runtime admission path: the
// session still gates on the static `BatchLimits` caps above. This back-derives a
// row / entry ceiling from the per-device in-batch budget and per-part byte
// coefficients, to be run against the on-device baseline. Part ③ ORT scratch has
// no static per-row coefficient and is carved out as a fixed lump-sum reservation
// (part③ scratch ceiling + other batch-internal items that cannot be estimated
// statically) before the per-row budget is divided; the coefficients below are
// pending that baseline.
struct BudgetRowCoefficients {
  std::size_t bytesPerRowInput;    // part ①: features × sizeof(float)
  std::size_t bytesPerRowResult;   // part ④: result width × sizeof(double)
  std::size_t bytesPerRowFeature;  // part ② fixed slots per row (observation)
  std::size_t lumpSumHeadroom;     // part ③ + un-estimatable batch-internal lump sum
};

// Max rows fitting `batchBudgetBytes` after the fixed per-row cost and the
// part③ lump-sum reservation. Returns 0 when the per-row cost overflows, is
// zero, the reservation exceeds the budget, or the budget cannot cover one row.
inline std::size_t rowsFromBudget(std::size_t batchBudgetBytes,
                                  const BudgetRowCoefficients& coeff) noexcept {
  std::size_t perRow;
  if (!checkedAdd(coeff.bytesPerRowInput, coeff.bytesPerRowResult, perRow) ||
      !checkedAdd(perRow, coeff.bytesPerRowFeature, perRow)) {
    return 0;
  }
  if (perRow == 0 || batchBudgetBytes < coeff.lumpSumHeadroom) {
    return 0;
  }
  const std::size_t remaining = batchBudgetBytes - coeff.lumpSumHeadroom;
  if (remaining < perRow) {
    return 0;
  }
  return remaining / perRow;
}

// Max distinct group entries fitting `batchBudgetBytes` at `bytesPerEntry`.
inline std::size_t entriesFromBudget(std::size_t batchBudgetBytes,
                                      std::size_t bytesPerEntry) noexcept {
  if (bytesPerEntry == 0 || batchBudgetBytes < bytesPerEntry) {
    return 0;
  }
  return batchBudgetBytes / bytesPerEntry;
}

// ── Session-resident observation estimates (observation-only, NOT admission) ──
//
// Unlike the per-batch part ② fixed slots above, these cover memory that stays
// resident for the whole session lifetime: the streaming cross-chunk group
// state and the loaded category vocabulary.
//
// IMPORTANT — the byte fields are a FIXED-COEFFICIENT STRUCTURAL ESTIMATE, NOT a
// conservative upper bound on actual resident memory. The coefficients carry the
// 2026-12-31 measured allocator and bucket terms (kResidentAllocBytes /
// kResidentBucketBytes), which brought the short-key stream estimate from 144 B
// to 208 B/entry against a measured 205–217 B; the remaining gap to a bound is
// still the usual:
//  - the fixed key billing length (`kKeyPartChars`) can be shorter than the real
//    serialized key, so key bytes may be under-estimated;
//  - unordered_map bucket arrays, rehash spare capacity, allocator metadata and
//    arena retention are not counted;
//  - the rolling deque's block/map allocation and unused block capacity are not
//    counted; only the retained sample payload is.
// Actual resident bytes can therefore be higher than the estimate. The measured
// facts (entry/bucket counts, real key bytes, sample count) are reported alongside
// so the estimate coefficient can be back-fitted against on-device RSS/PSS later.
// These are observation-only: not admission caps, not whole-process upper bounds,
// and the JS/Hermes heap and ORT scratch are excluded. The real resident
// baseline is read externally on-device (§15.1.1 / §16).

// Streaming state carried across chunks (§16.2): `features` map plus the cumsum /
// rolling / prefix-share group maps.
struct StreamResidentEstimate {
  // ── Measured facts read from the live containers ──
  std::size_t featureCount;
  std::size_t cumsumEntries;
  std::size_t cumsumBuckets;
  std::size_t rollingEntries;
  std::size_t rollingBuckets;
  std::size_t prefixEntries;
  std::size_t prefixBuckets;
  std::size_t rollingSamples;
  std::size_t keyBytesActual;  // Σ serialized grouping-key bytes across all maps
  // Live forecast sequence streams (§16.4.11), 0 when the schema is not streamed
  // through the forecasting path.
  std::size_t sequenceStreams;
  // Σ retained resolved feature-row payload across all sequence streams, bytes.
  // Measured (`data.size() * sizeof(double)`); the per-stream column name/index
  // tables that hold those rows are not counted.
  std::size_t featureRowBytes;

  // ── Fixed-coefficient structural estimate (NOT an upper bound) ──
  std::size_t featureMapBytes;  // feature-name keys + FeatureStreamState objects
  std::size_t cumsumBytes;
  std::size_t rollingBytes;     // RollingState objects + retained sample payload
  std::size_t prefixBytes;
  std::size_t totalBytes;
};

// Estimates the structural resident bytes of a streaming session. The `*Entries`
// / `*Buckets` / `rollingSamples` / `keyBytesActual` terms are measured facts
// from the live state; `featureCount` is the number of features holding stream
// state. Entry counts are runtime cardinality (high-cardinality groupBy grows
// these without bound), so they cannot be derived statically from the schema.
// `sequenceStreams` / `featureRowBytes` are the §16.4.11 forecasting-pool terms:
// the stream count is measured, the row payload is measured and added to the
// total as-is (so a carried row buffer is visible even when no group state
// exists, which is the incremental channel's normal shape).
// On arithmetic overflow every estimate field falls back to the size_t sentinel
// (not a real byte count); see the sentinel note at the bridge layer.
inline StreamResidentEstimate estimateStreamResidentBytes(
    std::size_t featureCount,
    std::size_t cumsumEntries,
    std::size_t cumsumBuckets,
    std::size_t rollingEntries,
    std::size_t rollingBuckets,
    std::size_t prefixEntries,
    std::size_t prefixBuckets,
    std::size_t rollingSamples,
    std::size_t keyBytesActual,
    std::size_t keyChars = kKeyPartChars,
    std::size_t sequenceStreams = 0,
    std::size_t featureRowBytes = 0) noexcept {
  StreamResidentEstimate est{};
  est.featureCount = featureCount;
  est.cumsumEntries = cumsumEntries;
  est.cumsumBuckets = cumsumBuckets;
  est.rollingEntries = rollingEntries;
  est.rollingBuckets = rollingBuckets;
  est.prefixEntries = prefixEntries;
  est.prefixBuckets = prefixBuckets;
  est.rollingSamples = rollingSamples;
  est.keyBytesActual = keyBytesActual;
  est.sequenceStreams = sequenceStreams;
  est.featureRowBytes = featureRowBytes;

  bool ok = true;

  const auto entryBlock = [&](std::size_t entries, std::size_t valueBytes,
                              std::size_t& out) {
    std::size_t node = 0, key = 0, alloc = 0, bucket = 0, value = 0;
    ok = ok && checkedMul(entries, kKeySlotOverhead, node) &&
         checkedMul(entries, keyChars, key) &&
         checkedMul(entries, kResidentAllocBytes, alloc) &&
         checkedMul(entries, kResidentBucketBytes, bucket) &&
         checkedMul(entries, valueBytes, value) &&
         checkedAdd(node, key, out) &&
         checkedAdd(out, alloc, out) &&
         checkedAdd(out, bucket, out) &&
         checkedAdd(out, value, out);
  };

  std::size_t featureNode, featureKey, featureValue;
  ok = checkedMul(featureCount, kKeySlotOverhead, featureNode) &&
       checkedMul(featureCount, keyChars, featureKey) &&
       checkedMul(featureCount, sizeof(FeatureStreamState), featureValue) &&
       checkedAdd(featureNode, featureKey, est.featureMapBytes) &&
       checkedAdd(est.featureMapBytes, featureValue, est.featureMapBytes);

  entryBlock(cumsumEntries, sizeof(CumSumState), est.cumsumBytes);
  entryBlock(rollingEntries, sizeof(RollingState), est.rollingBytes);
  entryBlock(prefixEntries, sizeof(PrefixShareState), est.prefixBytes);

  std::size_t sampleBytes;
  ok = ok && checkedMul(rollingSamples, sizeof(RollingSample), sampleBytes) &&
       checkedAdd(est.rollingBytes, sampleBytes, est.rollingBytes);

  auto overflow = [&]() {
    est.featureMapBytes = est.cumsumBytes = est.rollingBytes = est.prefixBytes =
        est.totalBytes = std::numeric_limits<std::size_t>::max();
  };
  if (!ok) {
    overflow();
    return est;
  }

  ok = checkedAdd(est.featureMapBytes, est.cumsumBytes, est.totalBytes) &&
       checkedAdd(est.totalBytes, est.rollingBytes, est.totalBytes) &&
       checkedAdd(est.totalBytes, est.prefixBytes, est.totalBytes) &&
       checkedAdd(est.totalBytes, est.featureRowBytes, est.totalBytes);
  if (!ok) {
    overflow();
  }
  return est;
}

// Category vocabulary resident for the session lifetime (§5.1 / §16 vocab row):
// one `unordered_map<string,int>` per categorical feature.
struct VocabResidentEstimate {
  // ── Measured facts read from the live map ──
  std::size_t entryCount;
  std::size_t bucketCount;
  std::size_t keyBytesActual;  // Σ category-key bytes
  // ── Fixed-coefficient structural estimate (NOT an upper bound) ──
  std::size_t entryBytes;     // node + allocator chunk + bucket + stored key + int value
  std::size_t keyBytesEstimated;  // fixed keyChars ceiling per entry
  std::size_t totalBytes;
};

inline VocabResidentEstimate estimateVocabResidentBytes(
    std::size_t entryCount, std::size_t bucketCount, std::size_t keyBytesActual,
    std::size_t keyChars = kKeyPartChars) noexcept {
 VocabResidentEstimate est{};
  est.entryCount = entryCount;
  est.bucketCount = bucketCount;
  est.keyBytesActual = keyBytesActual;

  std::size_t node = 0, value = 0, alloc = 0, bucket = 0, storedKey = 0;
  bool ok = checkedMul(entryCount, kKeySlotOverhead, node) &&
            checkedMul(entryCount, kResidentAllocBytes, alloc) &&
            checkedMul(entryCount, kResidentBucketBytes, bucket) &&
            // The loader keeps the ordered values vector as well as the index
            // map, so each entry holds a second std::string object.
            checkedMul(entryCount, sizeof(std::string), storedKey) &&
            checkedMul(entryCount, sizeof(int), value) &&
            checkedAdd(node, alloc, est.entryBytes) &&
            checkedAdd(est.entryBytes, bucket, est.entryBytes) &&
            checkedAdd(est.entryBytes, storedKey, est.entryBytes) &&
            checkedAdd(est.entryBytes, value, est.entryBytes) &&
            checkedMul(entryCount, keyChars, est.keyBytesEstimated) &&
            checkedAdd(est.entryBytes, est.keyBytesEstimated, est.totalBytes);
  if (!ok) {
    est.entryBytes = est.keyBytesEstimated = est.totalBytes =
        std::numeric_limits<std::size_t>::max();
  }
  return est;
}

}  // namespace nitro::onnx::tabular::engine
