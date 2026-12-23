#pragma once

#include <cstddef>

namespace nitro::onnx::tabular::engine {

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

}  // namespace nitro::onnx::tabular::engine
