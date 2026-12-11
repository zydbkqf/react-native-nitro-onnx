#pragma once

#include <cstddef>
#include <optional>

#include "ModelContract.hpp"

namespace nitro::onnx::text::model {

// P2-gaps §8.6: how many content tokens each side of a pair may keep.
//
// The policy is expressed in semantic roles (reference / answer), never in
// tokenizer positions. That distinction is the whole reason this file exists:
// `only_second` protects whichever text the caller passed second, so once
// `premiseSide` is `second` the same flag truncates the *reference* - and a
// truncated reference makes min(f, b) meaningless, which is the entire score.

enum class PairTruncationPolicy { TruncateAnswer, TruncateLongest, Error };

struct PairBudget {
  std::size_t reference = 0;  // content tokens kept on the reference side
  std::size_t answer = 0;
  bool referenceTruncated = false;
  bool answerTruncated = false;
};

// `contentBudget` is the window minus the pair template's special tokens; it is
// measured once by the caller and passed to both directions, so the two cannot
// disagree about how much room there is.

// `truncate-answer`: the reference is never cut. Nullopt means the reference
// plus the template already fills the window, so the answer has no room left -
// the caller must report INPUT_TOO_LONG rather than silently dropping reference
// tokens (that would be `truncate-longest` without saying so).
std::optional<PairBudget> allocateTruncateAnswer(std::size_t referenceTokens,
                                                std::size_t answerTokens,
                                                std::size_t contentBudget);

// `truncate-longest`: one pass, no iteration. The longer side yields; on a tie
// the reference is protected and the answer is cut. Both counts are computed
// from the inputs alone, so equal inputs cannot produce two different splits
// depending on which implementation order the loop happened to take.
std::optional<PairBudget> allocateTruncateLongest(std::size_t referenceTokens,
                                                 std::size_t answerTokens,
                                                 std::size_t contentBudget);

// Dispatches on policy; `Error` returns nullopt whenever either side overflows.
std::optional<PairBudget> allocatePair(const PairTruncationPolicy policy,
                                       std::size_t referenceTokens,
                                       std::size_t answerTokens,
                                       std::size_t contentBudget);

// Which direction a pair is being run in. `Forward` is reference => answer
// ("is the answer supported by the reference"), `Backward` is the reverse.
enum class PairDirection { Forward, Backward };

struct PairPlacement {
  bool referenceInFirst = true;  // false: the reference occupies the second slot
};

// §8.6's placement table, as a function instead of prose. The two-axis
// combination is where a hard-coded "forward uses only_second" breaks: that
// sentence only holds when the premise sits in the first slot.
PairPlacement placePair(PremiseSide premiseSide, PairDirection direction);

const char* toString(PairDirection direction);
const char* toString(PairTruncationPolicy policy);

}  // namespace nitro::onnx::text::model