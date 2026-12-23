#pragma once

#include <cstddef>
#include <limits>
#include <vector>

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

}  // namespace nitro::onnx::tabular::engine
