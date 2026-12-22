#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "ModelContract.hpp"

namespace nitro::onnx::text {

// Numeric half of the classifier / token-classifier / encoder engines, hoisted
// out of the engine translation units so these rules can be unit-tested without
// a session or ONNX Runtime. The engine still owns the session call, the tensor
// shape checks and the row slicing; everything below only sees plain rows of
// floats.

// One classifier candidate: `id` is the class index, `score` is the already
// activated class score.
struct LabelScore {
  std::int32_t id = 0;
  float score = 0;
};

// NER / POS subword aggregation (design §8.4).
enum class NerAggregation { First, Simple, Max };

/**
 * How many classes the classifier keeps per row. `all` keeps every class;
 * otherwise the top `topK` (capped at the class count) survive.
 */
inline size_t classifierKeep(size_t classes, size_t topK, bool all) {
  return all ? classes : (topK < classes ? topK : classes);
}

/**
 * Ranks one activated row of `classes` scores: score descending, ties keep the
 * lower id first so the order is reproducible. Then keeps the `keep` prefix.
 * The activation itself is applied by the caller through `activate`; this
 * function only reorders and trims the already-activated scores.
 */
std::vector<LabelScore> rankClassifyRow(const std::vector<float>& activated, size_t keep);

/**
 * Picks the best class index from a row of `classes` scores, ties by the lower
 * class index. Mirrors the engine's argmax: a strict greater-than keeps the
 * first (lowest id) candidate on a tie.
 */
size_t argmaxClass(const float* scores, size_t classes);

/**
 * Accumulates one subword row into a running aggregate.
 *  - `First`: the first subword already recorded wins; later rows are ignored.
 *  - `Simple`: logits are summed, averaged after the run closes.
 *  - `Max`: per-dimension maximum.
 * `aggregate` holds `classes` entries; `tokenLogits` holds the same count.
 */
void accumulateSubword(std::vector<float>& aggregate, const float* tokenLogits, size_t classes,
                       NerAggregation aggregation, size_t runCount);

/**
 * Closes a Simple aggregation: a summed run of `count` subwords is averaged.
 * First and Max are left unchanged. Returns the aggregate after averaging (the
 * engine activates the resulting row).
 */
void finishSimpleAggregate(std::vector<float>& aggregate, NerAggregation aggregation, size_t runCount);

/**
 * Similarity batch-size precondition (design §8.2): two texts travel in one
 * run, so a fixed-batch model has to accept them together or not at all.
 * Returns false when the model is neither dynamic batch nor a fixed batch of 2.
 */
inline bool similarityBatchAllowed(const ModelContract& contract) {
  return contract.dynamicBatch || contract.fixedBatch == 2;
}

}  // namespace nitro::onnx::text
