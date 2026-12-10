#include "model/RerankScoring.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace nitro::onnx::text {

double combineScore(const float* row, size_t classes, ScoreMode mode) {
  switch (mode) {
    case ScoreMode::Logit:
      return classes == 1 ? static_cast<double>(row[0]) : std::nan("");
    case ScoreMode::Sigmoid: {
      if (classes != 1) return std::nan("");
      const double value = static_cast<double>(row[0]);
      // Guard the two ends: exp(±large) would otherwise overflow to inf / 0 and
      // make a saturated logit look like a denominator artefact.
      if (value >= 0.0) {
        return 1.0 / (1.0 + std::exp(-value));
      }
      const double e = std::exp(value);
      return e / (1.0 + e);
    }
    case ScoreMode::Softmax1: {
      if (classes != 2) return std::nan("");
      const double a = static_cast<double>(row[0]);
      const double b = static_cast<double>(row[1]);
      const double max = std::max(a, b);
      const double ea = std::exp(a - max);
      const double eb = std::exp(b - max);
      return eb / (ea + eb);
    }
  }
  return std::nan("");
}

void sortAndTruncate(std::vector<RankedDocumentScore>& ranked, size_t topK) {
  std::sort(ranked.begin(), ranked.end(),
            [](const RankedDocumentScore& left, const RankedDocumentScore& right) {
              if (left.score != right.score) return left.score > right.score;
              return left.index < right.index;
            });
  if (topK < ranked.size()) ranked.resize(topK);
}

}  // namespace nitro::onnx::text
