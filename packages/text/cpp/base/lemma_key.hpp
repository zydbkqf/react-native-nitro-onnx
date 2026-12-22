#pragma once

#include <string>
#include <string_view>

namespace nitro::onnx::text {

// Unicode version of the simple lowercase mapping and the NFC tables this build
// actually contains (utf8proc 2.12.0). Recorded rather than assumed: the golden
// fixture states the version it was written against, and a mismatch must fail
// instead of quietly validating yesterday's table with today's expectations.
inline constexpr std::string_view kLemmaUnicodeVersion = "18.0.0";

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
// Pure-ASCII input takes a table-free path (ASCII is already NFC and lowercases
// within ASCII); it produces exactly what the full path would, and
// `lemma_key_test` holds it to that. `out` is cleared first and keeps its
// capacity, so a caller looping over tokens can pass the same string every time.
LemmaKeyStatus normalizeLemmaKey(std::string_view input, std::string& out);

// SHA-256 over every code point's simple lowercase mapping in this table
// (4-byte code point, 4-byte target, for U+0000..U+10FFFF minus surrogates).
// It answers "is this the same mapping table", which the Unicode version alone
// cannot: two patch releases can carry the same version label.
//
// Stored as a constant rather than computed at runtime because the walk costs
// ~70 ms on a desktop and several times that on a phone, and the answer cannot
// change during a process. `lemma_key_test` recomputes it from the linked table
// and fails when the two disagree - a stale constant must break the build's
// tests, not ship as a plausible-looking label.
inline constexpr const char* kLowercaseMappingDigest =
    "69d07ee5e2b6f7ad1df6960094564cd7d0d5b678064546af292cff214dd2a893";

// Index revision shared by every component that keys a lexicon through
// `normalizeLemmaKey` (lemmatizer dictionary, inflector paradigm table). One
// function because it is one contract: the fields change together or not at all,
// and two copies of the join would eventually disagree about a separator.
// `dataDigest` is the digest of the bytes that were loaded, not of the parsed
// table: reordering equivalent entries changes the artifact, not the answers.
std::string deriveIndexRevision(std::string_view normalizationOrder, std::string_view unicodeVersion,
                                std::string_view lowercaseMappingDigest, std::string_view dataDigest);

// The inflector answers from two files once a headword list is loaded: the
// paradigm table and the list the tie-break consults ("focus" against "focuse").
// One digest over both keeps the revision honest - two builds whose analyses can
// differ must not share one. `lexiconDigest` is empty in a build that ships no
// list, so a table-only index stays distinguishable from a table+list one.
std::string combineIndexDigests(std::string_view tableDigest, std::string_view lexiconDigest);

}  // namespace nitro::onnx::text