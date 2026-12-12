#pragma once

#include <string_view>

namespace nitro::onnx::text::morph {

// "Is this spelling a word?" - the only question the analyzer cannot answer from
// suffixes alone.
//
// Deliberately an interface, not a dependency: morph stays free of Hunspell and of
// file IO, so a build without the packaged list behaves exactly as it did before.
// The tie-break only asks about two spellings it already holds, so an
// implementation may be as slow as a hash lookup and no slower.
class WordLexicon {
 public:
  virtual ~WordLexicon() = default;

  /** True when the exact spelling is a headword of the list. Case-sensitive: the caller lowercases. */
  virtual bool contains(std::string_view word) const = 0;
};

}  // namespace nitro::onnx::text::morph