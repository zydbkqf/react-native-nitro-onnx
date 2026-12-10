#pragma once

#include <vector>

#include "base/sentence_break.hpp"
#include "dependency/DependencyTypes.hpp"

namespace nitro::onnx::text {

// §5.4 / P1-R2: dependency nodes come from the sentence segmenter's output with
// whitespace and pure-punctuation tokens removed. There is no re-tokenisation or
// fuzzy alignment: every node keeps the exact UTF-16 span it came from, so
// `text.slice(start, end) === token.text` holds for the caller.
//
// `spans` is what `splitSentences()` returned for the same `utf8`; sentences
// whose token list ends up empty are dropped, matching the "no tree for a
// punctuation-only sentence" rule.
DependencyAlignResult alignDependencyTokens(std::string_view utf8, const std::vector<SentenceSpan>& spans);

/** True when every code point in `utf8` is punctuation (utf8proc category P*). */
bool isPurePunctuation(std::string_view utf8);

}  // namespace nitro::onnx::text
