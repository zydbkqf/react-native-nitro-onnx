#include "dependency/DependencyBatcher.hpp"

namespace nitro::onnx::text {

DependencyBatchPlan planDependencyBatches(const std::vector<size_t>& sentenceTokenCounts,
                                          size_t maxBatchSize) {
  DependencyBatchPlan plan;
  if (maxBatchSize == 0 || sentenceTokenCounts.empty()) return plan;

  std::vector<size_t> batch;
  batch.reserve(maxBatchSize);
  for (size_t index = 0; index < sentenceTokenCounts.size(); ++index) {
    batch.push_back(index);
    if (batch.size() == maxBatchSize) {
      plan.batches.push_back(batch);
      batch.clear();
    }
  }
  if (!batch.empty()) plan.batches.push_back(std::move(batch));
  return plan;
}

}
