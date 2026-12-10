#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "dependency/DependencyTypes.hpp"

namespace nitro::onnx::text {

/**
 * Decodes one sentence of a biaffine parser (§5.4):
 *
 * - `arcScores` is row-major `n * (n + 1)`: row `i` scores head `0..n`, where
 *   column `0` means ROOT and column `j` (1-based) is token `j - 1`. Column
 *   `i + 1` (self-loop) is always masked out.
 * - `relIds` has one entry per token, indexing `labels.deprel`. `relScores`
 *   replaces it when the graph returns a per-head relation distribution
 *   (`n * (n + 1) * labels.deprel.size()`, row `i`, head `0..n`): the decoder
 *   then picks `argmax` at the head it selected, which keeps one owner for the
 *   "which head, therefore which relation vector" decision.
 * - `uposIds` is optional; when present it indexes `labels.upos`, otherwise the
 *   decoded token carries `upos = null`.
 *
 * The result is always a single-rooted tree: rows that pick no ROOT get the
 * best ROOT candidate forced, and cycles are broken by moving the most uncertain
 * node of the cycle to its next-best legal head. Ties resolve to the smaller
 * head id so the output does not depend on iteration order.
 */
DependencyDecodeResult decodeDependencySentence(const DependencySentence& sentence,
                                                const std::vector<float>& arcScores,
                                                const std::vector<int32_t>& relIds,
                                                const std::vector<int32_t>* uposIds,
                                                const DependencyLabelSet& labels,
                                                size_t maxTokens,
                                                const std::vector<float>* relScores = nullptr);

/** True when `head` reaches ROOT from every token (no cycle, single root). */
bool isSingleRootedTree(const std::vector<int32_t>& heads);

}
