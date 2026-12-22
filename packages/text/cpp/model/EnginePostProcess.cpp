#include "EnginePostProcess.hpp"

#include <algorithm>
#include <cmath>

namespace nitro::onnx::text {

std::vector<LabelScore> rankClassifyRow(const std::vector<float>& activated, size_t keep) {
  const size_t classes = activated.size();
  std::vector<LabelScore> row(classes);
  for (size_t c = 0; c < classes; ++c) {
    row[c].id = static_cast<std::int32_t>(c);
    row[c].score = activated[c];
  }
  // Ties keep the lower id first so the order is reproducible.
  std::stable_sort(row.begin(), row.end(),
                   [](const LabelScore& left, const LabelScore& right) { return left.score > right.score; });
  row.resize(keep < classes ? keep : classes);
  return row;
}

size_t argmaxClass(const float* scores, size_t classes) {
  size_t best = 0;
  for (size_t c = 1; c < classes; ++c) {
    if (scores[c] > scores[best]) best = c;
  }
  return best;
}

void accumulateSubword(std::vector<float>& aggregate, const float* tokenLogits, size_t classes,
                       NerAggregation aggregation, size_t runCount) {
  if (runCount == 0) {
    // First subword of the run replaces the placeholder aggregate.
    std::copy(tokenLogits, tokenLogits + classes, aggregate.begin());
    return;
  }
  if (aggregation == NerAggregation::Max) {
    for (size_t c = 0; c < classes; ++c) {
      aggregate[c] = std::max(aggregate[c], tokenLogits[c]);
    }
  } else if (aggregation == NerAggregation::Simple) {
    for (size_t c = 0; c < classes; ++c) {
      aggregate[c] += tokenLogits[c];
    }
  }
  // First: the opening subword already recorded, later rows are ignored.
}

void finishSimpleAggregate(std::vector<float>& aggregate, NerAggregation aggregation, size_t runCount) {
  if (aggregation == NerAggregation::Simple && runCount > 1) {
    for (float& value : aggregate) {
      value /= static_cast<float>(runCount);
    }
  }
}

}  // namespace nitro::onnx::text
