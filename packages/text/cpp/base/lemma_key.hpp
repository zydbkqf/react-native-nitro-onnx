#pragma once

#include <string>
#include <string_view>

namespace nitro::onnx::text {

// Unicode version of the simple lowercase mapping and the NFC tables this build
// actually contains (utf8proc 2.9.0). Recorded rather than assumed: the golden
// fixture states the version it was written against, and a mismatch must fail
// instead of quietly validating yesterday's table with today's expectations.
inline constexpr std::string_view kLemmaUnicodeVersion = "15.1.0";

enum class LemmaKeyStatus {
  Ok,
  /** Input is not well-formed UTF-8, or is not a Unicode scalar sequence. */
  InvalidUtf8,
};

// Lookup key for the lemmatizer index (P2-gaps §9.4): NFC first, then Unicode
// simple lowercase applied per code point.
//
// The order is part of the contract, not an implementation detail. Lowercasing
// `I` + U+0307 first gives `i` + U+0307; composing first gives `İ`, whose simple
// lowercase is `i`. One order makes the two spellings the same key, the other
// keeps them apart, so the golden fixture pairs `É` with `E` + U+0301 to pin it.
//
// Simple mapping only, and locale-independent: `İ` -> `i` with no combining dot,
// `ı` stays `ı` (distinct from `i`), `Σ` -> `σ` while `ς` stays itself, `ẞ` -> `ß`
// and never `ss`. Full case folding would merge `Straße` and `Strasse`, which is
// exactly the equivalence precise lookup must not claim.
LemmaKeyStatus normalizeLemmaKey(std::string_view input, std::string& out);

}  // namespace nitro::onnx::text