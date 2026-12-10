#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace nitro::onnx::text {

// Spell checking candidates are scored by our own edit distance, not by
// Hunspell's internal ranking: the contract fixes Damerau-Levenshtein over code
// points and `1 - distance / max(len(word), len(input))` (design §8.7 / §8.11).
struct SpellHit {
  std::string word;
  int32_t distance = 0;
  double score = 0.0;
};

// Hunspell opens .aff/.dic through real paths, so callers must hand it resolved
// files (the platform layer materialises assets into the app cache).
class HunspellAdapter {
 public:
  static std::unique_ptr<HunspellAdapter> create(const std::string& affPath, const std::string& dicPath);

  // Out of line: Impl is only defined in the .cpp, so the destructor must see it.
  ~HunspellAdapter();

  // `true` when the word is in the dictionary.
  bool check(const std::string& word) const;

  // Candidates ranked score desc → distance asc → lexicographic, capped at
  // `limit`. Returns nothing when the dictionary has no suggestion.
  std::vector<SpellHit> suggest(const std::string& word, size_t limit) const;

 private:
  HunspellAdapter() = default;

  struct Impl;
  std::unique_ptr<Impl> impl_;
  mutable std::mutex mutex_;
};

}  // namespace nitro::onnx::text
