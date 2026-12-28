#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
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

// Pair encoding (dev/P1-extend.md §3.2, §3.6, §4.1). `offsets` are relative to
// the side named by `sequenceIds`; specials keep the {-1,-1} sentinel.
struct TokenizedPair {
  std::vector<int32_t> ids;
  std::vector<Utf16Span> offsets;
  std::vector<int32_t> typeIds;
  std::vector<int32_t> wordIds;
  std::vector<int8_t> sequenceIds;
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
  /** §3.5: prebuilt library ABI does not match the header we compiled against. */
  AbiMismatch,
  /** §4.3 code 5: range too large for the ABI's u32 fields. */
  InputTooLong,
};

/** §3.2 `pairTruncation`; `maxLength == 0` still disables truncation. */
enum class PairTruncationStrategy {
  LongestFirst = 0,
  OnlySecond = 1,
};

// Owns a Rust-backed tokenizer. Offsets are converted to UTF-16 here, so the
// Rust side never has to know about surrogate pairs.
class TokenizerAdapter {
 public:
  /**
   * `error` receives AbiMismatch / InvalidJson so `load()` can tell a stale
   * prebuilt archive from a bad tokenizer.json (§3.5).
   */
  static std::unique_ptr<TokenizerAdapter> fromJson(std::string_view json,
                                                    TokenizerError* error = nullptr);

  TokenizerAdapter(const TokenizerAdapter&) = delete;
  TokenizerAdapter& operator=(const TokenizerAdapter&) = delete;
  ~TokenizerAdapter();

  /** Runtime probe behind §4.4; also forces the link-time reference. */
  static uint32_t abiVersion();

  // Single-sequence truncation keeps P0 semantics (longest_first).
  TokenizerError setTruncation(size_t maxLength);
  // §3.3 `_v2`; strategy is instance level and only set while loading.
  TokenizerError setTruncation(size_t maxLength, PairTruncationStrategy strategy);

  TokenizerError encode(std::string_view text, bool addSpecialTokens,
                        TokenizedSequence& out) const;

  /**
   * §4 pair entry. On success `out` is validated: template special count,
   * position and order, per-side offsets, monotonic word ids. `word_ids`
   * normalisation already happened inside the Rust layer (§4.2).
   */
  TokenizerError encodePair(std::string_view textA, std::string_view textB,
                            bool addSpecialTokens, TokenizedPair& out) const;

  TokenizerError decode(const std::vector<int32_t>& ids, bool skipSpecialTokens,
                        std::string& out) const;

  size_t vocabSize() const;

 private:
  explicit TokenizerAdapter(void* handle) : handle_(handle) {}

  /** §3.2: rejects a pair whose template shape or offsets do not hold. */
  static bool validatePairLayout(const TokenizedPair& pair);

  /**
   * §3.2 vs P0: the pair path may sit on `only_second`, but a single-sequence
   * encode must never inherit it — `only_second` on one side always fails.
   * Returns the setter error so a failed strategy switch cannot leave the next
   * pair truncating the wrong side silently. Caller holds `mutex_`.
   */
  TokenizerError applyStrategy(bool forPair) const;

  void* handle_ = nullptr;
  size_t maxLength_ = 0;
  PairTruncationStrategy pairStrategy_ = PairTruncationStrategy::OnlySecond;
  mutable PairTruncationStrategy activeStrategy_ = PairTruncationStrategy::LongestFirst;
  mutable bool hasTruncation_ = false;
  // Serializes every call into the shared Rust handle: the setter takes `&mut`
  // and encode/decode take `&self`, so the two must never overlap.
  mutable std::mutex mutex_;
};

const char* toString(TokenizerError error);

}  // namespace nitro::onnx::text
