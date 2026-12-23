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

// Upper-bound native result bytes for `rowCount` rows. Returns false on product
// overflow; the result width is static from the schema, so no separate element
// cap is applied here.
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
  const std::size_t resultBytes = elements * sizeof(double);
  if (bytesOut != nullptr) {
    *bytesOut = resultBytes;
  }
  return true;
}

// Combined admission estimate: part ① input tensors + part ④ native result
// doubles. ORT scratch, FeatureEngine intermediates, label strings and JS
// marshaling are not included. Returns false on any overflow or cap violation.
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
  if (bytesOut != nullptr) {
    *bytesOut = inputBytes + resultBytes;
  }
  return true;
}

// Fixed-width feature-engine slots derivable statically from the schema. This is
// an observation-only upper bound, NOT an admission cap. Explicitly excluded
// (cannot be reliably estimated statically): unordered_map nodes / buckets, every
// string (grouping keys, rowKey, raw cells, labels), ORT output tensors and run
// scratch (part ③), and JS-side marshaled objects.
struct FeatureFixedEstimate {
  std::size_t matrixBytes;   // N * F resolved doubles
  std::size_t auxBytes;      // N * W fixed-width per-row slots
  std::size_t windowBytes;   // rolling window samples
  std::size_t totalBytes;
};

inline bool isBatchLevelOp(const std::string& op) {
  return op == "share" || op.rfind("rolling_", 0) == 0 || op == "cumsum" ||
         op == "trend_slope" || op == "yoy" || op == "mom";
}

// Upper bound for the fixed-width part of part ②. Sizes map to the in-engine
// slots: a batch-level feature carries a rank index, an optional source value, a
// missing flag and a resolved date; a rolling window holds { pos, value }
// samples. The estimate is conservative where a slot is wider than its payload.
inline FeatureFixedEstimate estimateFixedFeatureBytes(std::size_t rowCount,
                                                     const schema::TabularSchema& schema) {
  const std::size_t f = schema.continuous.size() + schema.categorical.size();
  std::size_t w = 0;
  std::size_t windowSamples = 0;
  for (const auto& feature : schema.continuous) {
    if (!isBatchLevelOp(feature.op)) continue;
    ++w;
    if (feature.op.rfind("rolling_", 0) == 0 && feature.window) {
      windowSamples += static_cast<std::size_t>(feature.window->size);
    }
  }

  const std::size_t auxPerRow = sizeof(std::size_t) + sizeof(double) + sizeof(bool) +
                                sizeof(CalendarDate);
  const std::size_t windowPerSample = sizeof(std::size_t) + sizeof(double);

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
  if (est.matrixBytes == std::numeric_limits<std::size_t>::max() ||
      est.auxBytes == std::numeric_limits<std::size_t>::max() ||
      est.windowBytes == std::numeric_limits<std::size_t>::max() ||
      est.matrixBytes > std::numeric_limits<std::size_t>::max() - est.auxBytes ||
      est.matrixBytes + est.auxBytes > std::numeric_limits<std::size_t>::max() - est.windowBytes) {
    est.matrixBytes = est.auxBytes = est.windowBytes = est.totalBytes =
        std::numeric_limits<std::size_t>::max();
    return est;
  }
  est.totalBytes = est.matrixBytes + est.auxBytes + est.windowBytes;
  return est;
}

}  // namespace nitro::onnx::tabular::engine
