#pragma once

#include <string>
#include <string_view>

namespace nitro::onnx::text {

// What the guard did to a decode that finished. `None` means the model's own
// output came back untouched — which is also what a fallback reports, because
// there is nothing to guard when `text` is the original sentence.
enum class RewriteOutputGuard {
  None,
  TrailingEllipsis,
};

struct GuardedSentence {
  std::string text;
  RewriteOutputGuard guard = RewriteOutputGuard::None;
};

// One rule, and only one, because it is the only output defect this package has
// measured across every build in benchmarks/seq2seq-gec: the `t5-efficient`
// family ends a corrected sentence with a stray `...` where the source had none,
// on both dtypes - one sentence out of 34 for mini, one for tiny.
//
// Why strip rather than reject: the rest of those sentences is correct, so
// falling back would discard a right correction over punctuation. Why only when
// the source had none: a source that already ends in an ellipsis is a deliberate
// choice by the author, and removing it would be the package editing their text.
//
// What is deliberately absent: anything meant to catch over-correction.
// `gec-t5_small` changed `They have been waiting for an hour .` into `had been`,
// and no lexical rule distinguishes that from a real fix. A length or similarity
// threshold would fire on legitimate rewrites — trading a visible wrong answer
// for an invisible missing one — so that judgement stays with the caller.
GuardedSentence guardRewriteOutput(std::string_view source, std::string candidate);

}  // namespace nitro::onnx::text