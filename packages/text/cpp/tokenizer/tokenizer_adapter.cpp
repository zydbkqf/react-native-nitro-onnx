#include "tokenizer/tokenizer_adapter.hpp"

#include <algorithm>
#include <utility>

#include "tokenizer/nitro_tokenizers_abi.h"

namespace nitro::onnx::text {
namespace {

// Releases a Rust result struct when the C++ scope exits, so an exception from
// a copy / vector resize (bad_alloc) cannot leave the Rust buffers alive.
template <class T, void (*Free)(T*)>
struct RustResultGuard {
  T& result;
  explicit RustResultGuard(T& r) : result(r) {}
  ~RustResultGuard() { Free(&result); }
  RustResultGuard(const RustResultGuard&) = delete;
  RustResultGuard& operator=(const RustResultGuard&) = delete;
};

// Copies the token blob into per-token strings for both encode paths.
std::vector<std::string> splitTokens(const uint8_t* blob, const uint32_t* offsets, size_t len) {
  std::vector<std::string> tokens;
  tokens.reserve(len);
  for (size_t i = 0; i < len; ++i) {
    const uint32_t begin = offsets[i];
    const uint32_t end = offsets[i + 1];
    tokens.emplace_back(reinterpret_cast<const char*>(blob) + begin, end - begin);
  }
  return tokens;
}

TokenizerError mapEncodeFailure(int32_t rc) {
  switch (rc) {
    case 1: return TokenizerError::EncodeFailed;
    case 3: return TokenizerError::InvalidUtf8Input;
    case 4: return TokenizerError::EncodeFailed;
    case 5: return TokenizerError::InputTooLong;
    // 6: encoder output layout drift — an internal mismatch, not caller range.
    case 6: return TokenizerError::EncodeFailed;
    default: return TokenizerError::EncodeFailed;
  }
}

}  // namespace

const char* toString(TokenizerError error) {
  switch (error) {
    case TokenizerError::None: return "none";
    case TokenizerError::InvalidJson: return "invalid_json";
    case TokenizerError::InvalidUtf8Input: return "invalid_utf8_input";
    case TokenizerError::EncodeFailed: return "encode_failed";
    case TokenizerError::OffsetUnavailable: return "offset_unavailable";
    case TokenizerError::DecodeFailed: return "decode_failed";
    case TokenizerError::AbiMismatch: return "abi_mismatch";
    case TokenizerError::InputTooLong: return "input_too_long";
  }
  return "unknown";
}

uint32_t TokenizerAdapter::abiVersion() { return nt_tokenizer_abi_version(); }

std::unique_ptr<TokenizerAdapter> TokenizerAdapter::fromJson(std::string_view json,
                                                             TokenizerError* error) {
  // Referencing `nt_tokenizer_abi_version` makes a stale archive fail at link
  // time; the runtime compare covers an archive built against another header.
  if (abiVersion() != NITRO_TOKENIZER_ABI_EXPECTED) {
    if (error != nullptr) *error = TokenizerError::AbiMismatch;
    return nullptr;
  }
  if (json.empty()) {
    if (error != nullptr) *error = TokenizerError::InvalidJson;
    return nullptr;
  }
  void* handle = nt_tokenizer_create(reinterpret_cast<const uint8_t*>(json.data()), json.size());
  if (handle == nullptr) {
    if (error != nullptr) *error = TokenizerError::InvalidJson;
    return nullptr;
  }
  if (error != nullptr) *error = TokenizerError::None;
  return std::unique_ptr<TokenizerAdapter>(new TokenizerAdapter(handle));
}

TokenizerAdapter::~TokenizerAdapter() {
  if (handle_ != nullptr) nt_tokenizer_free(handle_);
}

TokenizerError TokenizerAdapter::setTruncation(size_t maxLength) {
  std::lock_guard<std::mutex> lock(mutex_);
  maxLength_ = maxLength;
  hasTruncation_ = maxLength > 0;
  pairStrategy_ = PairTruncationStrategy::LongestFirst;
  activeStrategy_ = PairTruncationStrategy::LongestFirst;
  return nt_tokenizer_set_truncation(handle_, maxLength) == 0 ? TokenizerError::None
                                                             : TokenizerError::EncodeFailed;
}

TokenizerError TokenizerAdapter::setTruncation(size_t maxLength, PairTruncationStrategy strategy) {
  std::lock_guard<std::mutex> lock(mutex_);
  maxLength_ = maxLength;
  hasTruncation_ = maxLength > 0;
  pairStrategy_ = strategy;
  // Install the pair strategy; `applyStrategy()` flips it per call.
  activeStrategy_ = strategy;
  const int32_t rc =
      nt_tokenizer_set_truncation_v2(handle_, maxLength, static_cast<int32_t>(strategy));
  return rc == 0 ? TokenizerError::None : TokenizerError::EncodeFailed;
}

TokenizerError TokenizerAdapter::applyStrategy(bool forPair) const {
  if (!hasTruncation_) return TokenizerError::None;
  const PairTruncationStrategy wanted = forPair ? pairStrategy_ : PairTruncationStrategy::LongestFirst;
  if (activeStrategy_ == wanted) return TokenizerError::None;
  const int32_t rc =
      nt_tokenizer_set_truncation_v2(handle_, maxLength_, static_cast<int32_t>(wanted));
  if (rc != 0) {
    // Keep the installed strategy when the switch fails; do not claim the wanted
    // side, or the next pair could truncate the wrong half. This is a backend
    // truncation failure, not a deserialization JSON error.
    return TokenizerError::EncodeFailed;
  }
  activeStrategy_ = wanted;
  return TokenizerError::None;
}

size_t TokenizerAdapter::vocabSize() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return nt_tokenizer_vocab_size(handle_);
}

TokenizerError TokenizerAdapter::encode(std::string_view text, bool addSpecialTokens,
                                        TokenizedSequence& out) const {
  std::lock_guard<std::mutex> lock(mutex_);
  if (TokenizerError strategy = applyStrategy(false); strategy != TokenizerError::None) {
    return strategy;
  }
  NtEncodeResult raw{};
  const int32_t rc = nt_tokenizer_encode(handle_, text.data(), text.size(),
                                        addSpecialTokens ? 1 : 0, &raw);
  if (rc != 0) return mapEncodeFailure(rc);
  RustResultGuard<NtEncodeResult, nt_encode_result_free> guard(raw);

  out.ids.assign(reinterpret_cast<int32_t*>(raw.ids), reinterpret_cast<int32_t*>(raw.ids) + raw.len);
  out.wordIds.assign(raw.word_ids, raw.word_ids + raw.len);
  out.specialMask.assign(raw.special_mask, raw.special_mask + raw.len);
  out.tokens = splitTokens(raw.tokens_blob, raw.token_offsets, raw.len);

  std::vector<ByteSpan> byteSpans;
  byteSpans.reserve(raw.len);
  for (size_t i = 0; i < raw.len; ++i) {
    // Rust reports (0,0) for special / added tokens; empty spans map to the
    // {-1,-1} sentinel below, which is exactly what §5.1 wants.
    byteSpans.push_back({raw.offsets[2 * i], raw.offsets[2 * i + 1]});
  }

  auto mapped = mapUtf8SpansToUtf16(text, byteSpans);

  if (mapped.status != OffsetMapStatus::Ok) {
    out.ids.clear();
    out.wordIds.clear();
    out.tokens.clear();
    out.specialMask.clear();
    out.offsets.clear();
    return TokenizerError::OffsetUnavailable;
  }
  out.offsets = std::move(mapped.spans);
  return TokenizerError::None;
}

bool TokenizerAdapter::validatePairLayout(const TokenizedPair& pair) {
  const size_t n = pair.ids.size();
  if (n == 0) return false;
  if (pair.offsets.size() != n || pair.typeIds.size() != n || pair.wordIds.size() != n ||
      pair.sequenceIds.size() != n || pair.specialMask.size() != n ||
      pair.tokens.size() != n) {
    return false;
  }
  // BERT / RoBERTa / DeBERTa templates all open and close with specials.
  if (pair.sequenceIds.front() != -1 || pair.sequenceIds.back() != -1) return false;

  size_t firstA = n;
  size_t lastA = 0;
  size_t firstB = n;
  size_t lastB = 0;
  size_t specials = 0;
  bool sawB = false;
  for (size_t i = 0; i < n; ++i) {
    switch (pair.sequenceIds[i]) {
      case 0:
        if (sawB) return false;  // A after B breaks the template order
        if (pair.specialMask[i] != 0) return false;
        firstA = std::min(firstA, i);
        lastA = i;
        break;
      case 1:
        sawB = true;
        if (pair.specialMask[i] != 0) return false;
        firstB = std::min(firstB, i);
        lastB = i;
        break;
      case -1:
        ++specials;
        break;
      default:
        return false;
    }
  }

  const bool hasA = firstA < n;
  const bool hasB = firstB < n;
  if (hasA && hasB && firstA > firstB) return false;
  // At least one separator special must sit between the two sides.
  if (hasA && hasB && firstB == lastA + 1) return false;
  // Specials may only sit before A, between A and B, or after B — never inside.
  for (size_t i = 0; i < n; ++i) {
    if (pair.sequenceIds[i] != -1) continue;
    const bool insideA = hasA && i > firstA && i < lastA;
    const bool insideB = hasB && i > firstB && i < lastB;
    if (insideA || insideB) return false;
  }
  // Prefix + separator + suffix: any live side needs all three (§3.2).
  if ((hasA || hasB) && specials < 3) return false;
  return true;
}

TokenizerError TokenizerAdapter::encodePair(std::string_view textA, std::string_view textB,
                                            bool addSpecialTokens, TokenizedPair& out) const {
  std::lock_guard<std::mutex> lock(mutex_);
  if (TokenizerError strategy = applyStrategy(true); strategy != TokenizerError::None) {
    return strategy;
  }
  NtEncodePairResult raw{};
  const int32_t rc = nt_tokenizer_encode_pair(handle_, textA.data(), textA.size(), textB.data(),
                                              textB.size(), addSpecialTokens ? 1 : 0, &raw);
  if (rc != 0) return mapEncodeFailure(rc);
  RustResultGuard<NtEncodePairResult, nt_encode_pair_result_free> guard(raw);

  const size_t n = raw.len;
  std::vector<ByteSpan> spanA(n, ByteSpan{0, 0});
  std::vector<ByteSpan> spanB(n, ByteSpan{0, 0});
  bool haveA = false;
  bool haveB = false;
  for (size_t i = 0; i < n; ++i) {
    const uint32_t start = raw.offsets[2 * i];
    const uint32_t end = raw.offsets[2 * i + 1];
    if (raw.sequence_ids[i] == 0) {
      spanA[i] = {start, end};
      haveA = true;
    } else if (raw.sequence_ids[i] == 1) {
      spanB[i] = {start, end};
      haveB = true;
    }
  }

  TokenizedPair built;
  built.ids.assign(reinterpret_cast<int32_t*>(raw.ids), reinterpret_cast<int32_t*>(raw.ids) + n);
  built.typeIds.assign(reinterpret_cast<int32_t*>(raw.type_ids),
                       reinterpret_cast<int32_t*>(raw.type_ids) + n);
  built.wordIds.assign(raw.word_ids, raw.word_ids + n);
  built.sequenceIds.assign(raw.sequence_ids, raw.sequence_ids + n);
  built.specialMask.assign(raw.special_mask, raw.special_mask + n);
  built.tokens = splitTokens(raw.tokens_blob, raw.token_offsets, n);

  // Offsets are relative to their own input, so each side maps against its own
  // string (§4.1) instead of a concatenated A+B.
  std::vector<Utf16Span> mapped(n, Utf16Span{});
  OffsetMapStatus status = OffsetMapStatus::Ok;
  if (haveA) {
    auto result = mapUtf8SpansToUtf16(textA, spanA);
    if (result.status != OffsetMapStatus::Ok) {
      status = result.status;
    } else {
      for (size_t i = 0; i < n; ++i) {
        if (built.sequenceIds[i] == 0) mapped[i] = result.spans[i];
      }
    }
  }
  if (status == OffsetMapStatus::Ok && haveB) {
    auto result = mapUtf8SpansToUtf16(textB, spanB);
    if (result.status != OffsetMapStatus::Ok) {
      status = result.status;
    } else {
      for (size_t i = 0; i < n; ++i) {
        if (built.sequenceIds[i] == 1) mapped[i] = result.spans[i];
      }
    }
  }
  if (status != OffsetMapStatus::Ok) {
    return status == OffsetMapStatus::InvalidUtf8 ? TokenizerError::InvalidUtf8Input
                                                 : TokenizerError::OffsetUnavailable;
  }
  built.offsets = std::move(mapped);

  if (!validatePairLayout(built)) return TokenizerError::EncodeFailed;
  out = std::move(built);
  return TokenizerError::None;
}

TokenizerError TokenizerAdapter::decode(const std::vector<int32_t>& ids, bool skipSpecialTokens,
                                        std::string& out) const {
  std::lock_guard<std::mutex> lock(mutex_);
  NtDecodeResult raw{};
  const int32_t rc = nt_tokenizer_decode(
      handle_, reinterpret_cast<const uint32_t*>(ids.data()), ids.size(),
      skipSpecialTokens ? 1 : 0, &raw);
  if (rc != 0) return TokenizerError::DecodeFailed;
  RustResultGuard<NtDecodeResult, nt_decode_result_free> guard(raw);
  out.assign(reinterpret_cast<const char*>(raw.text), raw.len);
  return TokenizerError::None;
}

}  // namespace nitro::onnx::text
