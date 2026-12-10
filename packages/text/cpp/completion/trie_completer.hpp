#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace nitro::onnx::text {

// One dictionary entry: the full word and how often it was seen. The dictionary
// file carries frequencies (word freq [tag] per line, jieba-compatible), so the
// scorer can normalise against the largest frequency in the dictionary instead
// of inventing a scale (design §8.8, §8.11).
struct CompletionEntry {
  std::string text;
  double frequency = 0.0;
};

struct CompletionHit {
  std::string text;
  double score = 0.0;
  double frequency = 0.0;
};

enum class CompleterError {
  None,
  EmptyDictionary,
  InvalidLine,
};

// Prefix trie with a frequency on terminal nodes. Completion is a pure read
// once the trie is built, so callers can query it concurrently.
class TrieCompleter {
 public:
  // Parses `text` in place. Blank lines and comments (`#`) are skipped; a line
  // whose first field is missing is InvalidLine, so a truncated dictionary is
  // reported instead of silently completing a smaller vocabulary.
  CompleterError build(const std::string& dictionary);

  // Returns at most `limit` entries whose text starts with `prefix`. An empty
  // prefix is legal and yields the most frequent entries (design §8.8).
  std::vector<CompletionHit> complete(const std::string& prefix, size_t limit) const;

  size_t size() const { return entries_.size(); }
  bool empty() const { return entries_.empty(); }

 private:
  struct Node {
    std::unordered_map<char32_t, uint32_t> next;
    // Index into entries_ when a word ends here, otherwise kNoEntry.
    size_t terminal = kNoEntry;
  };

  static constexpr size_t kNoEntry = static_cast<size_t>(-1);

  // Walks `codePoints` from `node` and collects terminals below it.
  void collect(uint32_t node, std::vector<CompletionHit>& hits) const;
  CompletionHit makeHit(size_t entryIndex) const;

  std::vector<Node> nodes_;
  std::vector<CompletionEntry> entries_;
  double maxFrequency_ = 0.0;
};

}  // namespace nitro::onnx::text
