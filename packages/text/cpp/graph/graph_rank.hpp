#pragma once

#include <cstddef>
#include <unordered_map>
#include <vector>

namespace nitro::onnx::text {

// Weighted, undirected adjacency used by both sentence TextRank and the word
// keyword graph. `n` nodes, `edges[i]` maps neighbour -> weight.
using WeightedAdjacency = std::vector<std::unordered_map<size_t, double>>;

// PageRank with a uniform teleport, 30 iterations and damping 0.85. Returns the
// raw (unnormalised) rank per node; callers normalise against their own best.
std::vector<double> rankGraph(size_t n, const WeightedAdjacency& edges);

}  // namespace nitro::onnx::text
