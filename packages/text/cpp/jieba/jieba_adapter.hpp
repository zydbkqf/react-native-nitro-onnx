#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "base/utf8_offset.hpp"

namespace nitro::onnx::text {

// One Chinese word with its ictclas tag and source span.
struct SegToken {
  std::string text;
  Utf16Span span;  // UTF-16 code units against the original input
  std::string tag;
};

enum class JiebaStatus {
  Ok,
  DictLoadFailed,
  HmmLoadFailed,
  UserDictLoadFailed,
  InvalidUtf8Input,
  /** cppjieba dropped or reordered input bytes (adapter bug, never text). */
  OffsetMismatch,
};

struct JiebaResult {
  JiebaStatus status = JiebaStatus::Ok;
  size_t errorByte = 0;
  std::vector<SegToken> tokens;
};

// Wraps cppjieba's MixSegment (max-probability dict + HMM for OOV) and its
// ictclas POS tagger. cppjieba reads dictionaries from real files, so callers
// must hand over absolute paths (design §6.3, errata 32).
//
// Not thread-safe: word segmentation mutates per-call buffers only, but
// cppjieba's dict trie is read-only after load. One instance per TextTokenizer.
class JiebaSegmenter {
 public:
  JiebaSegmenter();
  JiebaSegmenter(const JiebaSegmenter&) = delete;
  JiebaSegmenter& operator=(const JiebaSegmenter&) = delete;
  ~JiebaSegmenter();

  // Loads the main dictionary and the HMM model; `userDictPath` is optional.
  JiebaResult load(const std::string& dictPath, const std::string& hmmPath,
                   const std::string& userDictPath = std::string());

  bool loaded() const;

  // `hmm` enables out-of-vocabulary discovery. Offsets are UTF-16 code units
  // and `tokens[i].text` always equals `input.slice(start, end)` (§8.1).
  JiebaResult segment(std::string_view input, bool hmm);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace nitro::onnx::text
