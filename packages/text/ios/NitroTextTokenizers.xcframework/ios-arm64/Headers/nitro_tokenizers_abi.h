#pragma once

#include <cstddef>
#include <cstdint>

// C ABI exported by packages/text/rust/nitro_tokenizers.
extern "C" {

typedef void* NtTokenizerHandle;

typedef struct NtEncodeResult {
  uint32_t* ids;
  size_t len;
  uint32_t* offsets;  // 2 * len, UTF-8 byte offsets
  int32_t* word_ids;
  uint32_t* type_ids;
  uint8_t* special_mask;
  uint8_t* tokens_blob;
  size_t tokens_blob_len;
  uint32_t* token_offsets;  // len + 1
} NtEncodeResult;

typedef struct NtDecodeResult {
  uint8_t* text;
  size_t len;
} NtDecodeResult;

NtTokenizerHandle nt_tokenizer_create(const uint8_t* json, size_t len);
void nt_tokenizer_free(NtTokenizerHandle handle);
int32_t nt_tokenizer_set_truncation(NtTokenizerHandle handle, size_t max_length);
int32_t nt_tokenizer_encode(const NtTokenizerHandle handle, const char* text, size_t len,
                            int32_t add_special_tokens, NtEncodeResult* out);
void nt_encode_result_free(NtEncodeResult* result);
int32_t nt_tokenizer_decode(const NtTokenizerHandle handle, const uint32_t* ids, size_t len,
                            int32_t skip_special_tokens, NtDecodeResult* out);
void nt_decode_result_free(NtDecodeResult* result);
size_t nt_tokenizer_vocab_size(const NtTokenizerHandle handle);

}  // extern "C"
