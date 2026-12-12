#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace nitro::onnx::text {

// How a greedy decode ended. Two values, because they are two different
// answers: `eos` is a complete sentence, `max-new-tokens` is a sentence the
// budget cut in half. Cancellation and a memory cap are exceptions, not values
// - a caller that receives "half a sentence" must not mistake it for "no
// change needed", so those two never appear here (dev/P2-gaps.md §12).
enum class Seq2SeqFinish { Eos, MaxNewTokens };

const char* seq2SeqFinishName(Seq2SeqFinish finish);

// The three ids the decoder loop is built around. They come from the model
// catalog, never from the tokenizer's defaults: mT5 uses `pad` (0) as its
// decoder start, so "start from bos" is wrong for exactly the model we ship,
// and silently wrong - it produces text.
struct Seq2SeqIds {
  std::int32_t decoderStart = 0;
  std::int32_t eos = 0;
  std::int32_t pad = 0;
};

struct GreedySettings {
  Seq2SeqIds ids;
  std::size_t maxNewTokens = 1;
  // Declared vocabulary size, used to reject a graph that returns a different
  // one. 0 means "believe the first step", which the catalog never allows.
  std::size_t vocabSize = 0;
};

struct GreedyOutcome {
  /** Generated ids, `decoderStart` and the final `eos` excluded. */
  std::vector<std::int32_t> ids;
  Seq2SeqFinish finish = Seq2SeqFinish::MaxNewTokens;
};

/**
 * One decoder step: given the ids fed so far (including `decoderStart`), return
 * the logits for the next position. Throwing from here aborts the decode and the
 * exception is propagated unchanged, which is how cancellation and a memory cap
 * leave the loop without becoming a `finishReason`.
 */
using LogitsFn = std::function<std::vector<float>(const std::vector<std::int32_t>& decoderInputIds)>;

/**
 * Greedy loop over an encoder-decoder decoder.
 *
 * Ties go to the lowest id, because "whatever the runtime's argmax happened to
 * return" is not reproducible across execution providers and the token-level
 * golden would then depend on the EP.
 *
 * `pad` is treated as an ordinary token: a decoder that emits it mid-sequence
 * has produced a wrong sentence, and dropping it would turn a visible defect
 * into a slightly shorter one. Only `eos` ends the loop.
 */
GreedyOutcome greedyDecode(const GreedySettings& settings, const LogitsFn& nextLogits);

}  // namespace nitro::onnx::text