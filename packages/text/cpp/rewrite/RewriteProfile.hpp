#pragma once

#include <cstddef>
#include <functional>
#include <string>
#include <string_view>

#include "model/Seq2SeqDecode.hpp"
#include "model/Seq2SeqEngine.hpp"
#include "rewrite/RewriteGuard.hpp"
#include "tokenizer/tokenizer_adapter.hpp"

namespace nitro::onnx::text {

// The GEC profile's configuration, all of it from the catalog entry: the prompt
// prefix is what tells a multi-task seq2seq checkpoint which task it is running,
// and getting it from code instead of data is how "grammar: " ends up baked into
// a package that also ships translation.
struct RewriteConfig {
  /** Prepended to the sentence before encoding. Empty means no prefix. */
  std::string promptPrefix;
  /**
   * mT5/T5 expect the source to end with the eos id; leaving it off shifts the
   * decoder's first step without any visible error. Both this id and the
   * engine's `ids.eos` come from the same catalog entry.
   */
  bool appendSourceEos = true;
  std::int32_t sourceEosId = 0;
};

struct RewriteResult {
  /** The rewritten sentence, or the original when `truncated` / `decodeFailed`. */
  std::string text;
  /** The decoder ran out of budget, so the original sentence is returned. */
  bool truncated = false;
  /**
   * The decoder produced ids the tokenizer could not turn back into text. The
   * original sentence is returned rather than the untokenizable remainder: a
   * half-decoded string shown as a correction is worse than no correction.
   */
  bool decodeFailed = false;
  /**
   * What the guard did to a decode that finished; `None` on every fallback,
   * because there the text is the original sentence and nothing was guarded.
   */
  RewriteOutputGuard guard = RewriteOutputGuard::None;
};

/**
 * Sentence-level rewriting through a seq2seq engine. One public step, no
 * generation parameters: the caller passes a sentence, not a prompt, and there
 * is nothing to sample, temperature or top-k.
 *
 * The tokenizer must be the artifact's own and must not carry a truncation
 * limit: a truncated prompt would rewrite the beginning of a sentence while the
 * rest stays wrong, and the result would be reported as a full success. The
 * engine's `maxSourceTokens` is the cap, and it throws INPUT_TOO_LONG.
 */
class RewriteProfile {
 public:
  RewriteProfile(const Seq2SeqEngine& engine, const TokenizerAdapter& tokenizer, RewriteConfig config);

  RewriteResult rewrite(std::string_view text, const std::function<bool()>& cancelled = nullptr) const;

 private:
  const Seq2SeqEngine& engine_;
  const TokenizerAdapter& tokenizer_;
  RewriteConfig config_;
};

}  // namespace nitro::onnx::text