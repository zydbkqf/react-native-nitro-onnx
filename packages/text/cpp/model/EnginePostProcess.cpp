#include "EnginePostProcess.hpp"

#include <algorithm>
#include <cmath>
#include <string>

#include "TextErrors.hpp"

namespace nitro::onnx::text {

void requireFinite(const float* values, size_t count, const char* what) {
  for (size_t i = 0; i < count; ++i) {
    if (!std::isfinite(values[i])) {
      throw TextException(TextErrorCode::InferenceFailed,
                          std::string(what) + " contain a non-finite value (NaN or infinity)");
    }
  }
}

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

std::optional<size_t> argmaxClass(const float* scores, size_t classes) {
  if (classes == 0) return std::nullopt;
  size_t best = 0;
  for (size_t c = 1; c < classes; ++c) {
    if (scores[c] > scores[best]) best = c;
  }
  return best;
}

void accumulateSubword(std::vector<float>& aggregate, std::span<const float> tokenLogits,
                       NerAggregation aggregation, size_t runCount) {
  const size_t classes = aggregate.size();
  if (tokenLogits.size() != classes) {
    throw TextException(TextErrorCode::InferenceFailed, "subword logits do not match the class count");
  }
  if (runCount == 0) {
    // First subword of the run replaces the placeholder aggregate.
    std::copy(tokenLogits.begin(), tokenLogits.end(), aggregate.begin());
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
