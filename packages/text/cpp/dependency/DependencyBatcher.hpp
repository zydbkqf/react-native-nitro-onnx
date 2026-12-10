#pragma once

#include <cstddef>
#include <vector>

namespace nitro::onnx::text {

/**
 * §3.12: `parse()` splits the sentences it found itself, because the caller
 * cannot know how many sentences a text contains. Consecutive sentence indices
 * are grouped so results keep input order; every batch holds at most
 * `maxBatchSize` sentences and `BATCH_TOO_LARGE` is never produced.
 *
 * `maxBatchSize == 0` yields no batches; the config layer rejects it before
 * this is called.
 */
struct DependencyBatchPlan {
  std::vector<std::vector<size_t>> batches;
};

DependencyBatchPlan planDependencyBatches(const std::vector<size_t>& sentenceTokenCounts, size_t maxBatchSize);

}
