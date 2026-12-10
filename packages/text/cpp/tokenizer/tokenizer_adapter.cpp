#include "tokenizer/tokenizer_adapter.hpp"

#include <utility>

#include "tokenizer/nitro_tokenizers_abi.h"

namespace nitro::onnx::text {

std::unique_ptr<TokenizerAdapter> TokenizerAdapter::fromJson(std::string_view json) {
  if (json.empty()) return nullptr;
  void* handle = nt_tokenizer_create(reinterpret_cast<const uint8_t*>(json.data()), json.size());
  if (handle == nullptr) return nullptr;
  return std::unique_ptr<TokenizerAdapter>(new TokenizerAdapter(handle));
}

TokenizerAdapter::~TokenizerAdapter() {
  if (handle_ != nullptr) nt_tokenizer_free(handle_);
}

TokenizerError TokenizerAdapter::setTruncation(size_t maxLength) {
  return nt_tokenizer_set_truncation(handle_, maxLength) == 0 ? TokenizerError::None
                                                             : TokenizerError::InvalidJson;
}

size_t TokenizerAdapter::vocabSize() const { return nt_tokenizer_vocab_size(handle_); }

TokenizerError TokenizerAdapter::encode(std::string_view text, bool addSpecialTokens,
                                        TokenizedSequence& out) const {
  NtEncodeResult raw{};
  const int32_t rc = nt_tokenizer_encode(handle_, text.data(), text.size(),
                                        addSpecialTokens ? 1 : 0, &raw);
  if (rc != 0) {
    switch (rc) {
      case 1: return TokenizerError::EncodeFailed;
      case 3: return TokenizerError::InvalidUtf8Input;
      default: return TokenizerError::EncodeFailed;
    }
  }

  out.ids.assign(reinterpret_cast<int32_t*>(raw.ids), reinterpret_cast<int32_t*>(raw.ids) + raw.len);
  out.wordIds.assign(raw.word_ids, raw.word_ids + raw.len);
  out.specialMask.assign(raw.special_mask, raw.special_mask + raw.len);

  out.tokens.clear();
  out.tokens.reserve(raw.len);
  for (size_t i = 0; i < raw.len; ++i) {
    const size_t begin = raw.token_offsets[i];
    const size_t end = raw.token_offsets[i + 1];
    out.tokens.emplace_back(reinterpret_cast<const char*>(raw.tokens_blob) + begin, end - begin);
  }

  std::vector<ByteSpan> byteSpans;
  byteSpans.reserve(raw.len);
  for (size_t i = 0; i < raw.len; ++i) {
    // Rust reports (0,0) for special / added tokens; empty spans map to the
    // {-1,-1} sentinel below, which is exactly what §5.1 wants.
    byteSpans.push_back({raw.offsets[2 * i], raw.offsets[2 * i + 1]});
  }

  auto mapped = mapUtf8SpansToUtf16(text, byteSpans);
  nt_encode_result_free(&raw);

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

TokenizerError TokenizerAdapter::decode(const std::vector<int32_t>& ids, bool skipSpecialTokens,
                                        std::string& out) const {
  NtDecodeResult raw{};
  const int32_t rc = nt_tokenizer_decode(
      handle_, reinterpret_cast<const uint32_t*>(ids.data()), ids.size(),
      skipSpecialTokens ? 1 : 0, &raw);
  if (rc != 0) return TokenizerError::DecodeFailed;
  out.assign(reinterpret_cast<const char*>(raw.text), raw.len);
  nt_decode_result_free(&raw);
  return TokenizerError::None;
}

}  // namespace nitro::onnx::text
