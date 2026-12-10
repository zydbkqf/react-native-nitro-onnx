#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "base/utf8_offset.hpp"

namespace nitro::onnx::text {

// One encoded sequence in the shape of P0-design §5 EncodedBatch (single row).
struct TokenizedSequence {
  std::vector<int32_t> ids;
  std::vector<Utf16Span> offsets;  // UTF-16 code units; [-1,-1] for special / prefix
  std::vector<int32_t> wordIds;
  std::vector<uint8_t> specialMask;
  std::vector<std::string> tokens;
};

enum class TokenizerError {
  None,
  InvalidJson,
  InvalidUtf8Input,
  EncodeFailed,
  OffsetUnavailable,
  DecodeFailed,
};

// Owns a Rust-backed tokenizer. Offsets are converted to UTF-16 here, so the
// Rust side never has to know about surrogate pairs.
class TokenizerAdapter {
 public:
  static std::unique_ptr<TokenizerAdapter> fromJson(std::string_view json);

  TokenizerAdapter(const TokenizerAdapter&) = delete;
  TokenizerAdapter& operator=(const TokenizerAdapter&) = delete;
  ~TokenizerAdapter();

  // 0 disables truncation.
  TokenizerError setTruncation(size_t maxLength);

  TokenizerError encode(std::string_view text, bool addSpecialTokens,
                        TokenizedSequence& out) const;

  TokenizerError decode(const std::vector<int32_t>& ids, bool skipSpecialTokens,
                        std::string& out) const;

  size_t vocabSize() const;

 private:
  explicit TokenizerAdapter(void* handle) : handle_(handle) {}
  void* handle_ = nullptr;
};

}  // namespace nitro::onnx::text
