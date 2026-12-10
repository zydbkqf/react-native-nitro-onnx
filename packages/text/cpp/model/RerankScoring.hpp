#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "ModelContract.hpp"

namespace nitro::onnx::text {

/** One ranked document; `index` is the caller's original position. */
struct RankedDocumentScore {
  std::int32_t index = 0;
  double score = 0;
};

/**
 * §3.4 score transform. `C == 1` covers `logit` / `sigmoid`, `C == 2` covers
 * `softmax1`; a NaN result means the width and scoreMode disagree, which the
 * caller turns into MODEL_CONTRACT_MISMATCH.
 */
double combineScore(const float* row, size_t classes, ScoreMode mode);

/**
 * §5.11 ordering: score descending, ties by original index. Total order, so
 * chunk boundaries never affect the output. `topK` keeps the prefix; 0 is the
 * caller's short-circuit and is handled before scoring.
 */
void sortAndTruncate(std::vector<RankedDocumentScore>& ranked, size_t topK);

}  // namespace nitro::onnx::text
