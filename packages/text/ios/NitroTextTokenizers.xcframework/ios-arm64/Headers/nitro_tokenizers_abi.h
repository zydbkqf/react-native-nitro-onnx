#pragma once

#include <cstddef>
#include <cstdint>

// C ABI exported by packages/text/rust/nitro_tokenizers.
//
// Version 2 (dev/P1-extend.md §3.3, §3.5, §3.6, §4) adds the ABI version
// probe, the strategy-carrying truncation entry point and the pair surface.
// The prebuilt static libraries must be rebuilt whenever this value changes;
// the adapter links `nt_tokenizer_abi_version` so a stale archive fails at
// build time instead of silently writing an old struct layout.
#define NITRO_TOKENIZER_ABI_EXPECTED 2u

extern "C" {

typedef void* NtTokenizerHandle;

typedef enum NtTruncationStrategy {
  NT_TRUNC_LONGEST_FIRST = 0,
  NT_TRUNC_ONLY_SECOND = 1
} NtTruncationStrategy;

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

typedef struct NtEncodePairResult {
  uint32_t* ids;           // len
  size_t len;
  uint32_t* offsets;       // 2 * len, UTF-8 byte offsets relative to the token's own input
  int32_t* word_ids;       // len, normalised per side (§4.2); -1 = non-word
  uint32_t* type_ids;      // len, tokenizer output verbatim
  int8_t* sequence_ids;    // len, 0 = A, 1 = B, -1 = special
  uint8_t* special_mask;   // len
  uint8_t* tokens_blob;
  size_t tokens_blob_len;
  uint32_t* token_offsets; // len + 1
} NtEncodePairResult;

typedef struct NtDecodeResult {
  uint8_t* text;
  size_t len;
} NtDecodeResult;

NtTokenizerHandle nt_tokenizer_create(const uint8_t* json, size_t len);
void nt_tokenizer_free(NtTokenizerHandle handle);
int32_t nt_tokenizer_set_truncation(NtTokenizerHandle handle, size_t max_length);
// Same as the v1 entry point but with an explicit strategy; `max_length == 0`
// still disables truncation. An unknown strategy is rejected with code 1.
uint32_t nt_tokenizer_abi_version(void);
int32_t nt_tokenizer_set_truncation_v2(NtTokenizerHandle handle, size_t max_length,
                                       int32_t strategy);
int32_t nt_tokenizer_encode(const NtTokenizerHandle handle, const char* text, size_t len,
                            int32_t add_special_tokens, NtEncodeResult* out);
void nt_encode_result_free(NtEncodeResult* result);
int32_t nt_tokenizer_encode_pair(NtTokenizerHandle handle,
                                 const char* text_a, size_t len_a,
                                 const char* text_b, size_t len_b,
                                 int32_t add_special_tokens,
                                 NtEncodePairResult* out);
void nt_encode_pair_result_free(NtEncodePairResult* result);
int32_t nt_tokenizer_decode(const NtTokenizerHandle handle, const uint32_t* ids, size_t len,
                            int32_t skip_special_tokens, NtDecodeResult* out);
void nt_decode_result_free(NtDecodeResult* result);
size_t nt_tokenizer_vocab_size(const NtTokenizerHandle handle);

}  // extern "C"
