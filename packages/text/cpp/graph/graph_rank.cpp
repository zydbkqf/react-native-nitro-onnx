#include "graph/graph_rank.hpp"

#include <algorithm>

namespace nitro::onnx::text {

std::vector<double> rankGraph(size_t n, const WeightedAdjacency& edges) {
  if (n == 0) return {};

  constexpr size_t kIterations = 30;
  constexpr double kDamping = 0.85;

  std::vector<double> rank(n, 1.0 / static_cast<double>(n));
  std::vector<double> next(n, 0.0);
  std::vector<double> outSum(n, 0.0);
  for (size_t i = 0; i < n; ++i) {
    for (const auto& [_, weight] : edges[i]) outSum[i] += weight;
  }
  for (size_t iteration = 0; iteration < kIterations; ++iteration) {
    for (size_t i = 0; i < n; ++i) {
      double incoming = 0.0;
      for (const auto& [source, weight] : edges[i]) {
        if (outSum[source] <= 0.0) continue;
        incoming += weight / outSum[source] * rank[source];
      }
      next[i] = (1.0 - kDamping) / static_cast<double>(n) + kDamping * incoming;
    }
    rank.swap(next);
  }
  return rank;
}

}  // namespace nitro::onnx::text
