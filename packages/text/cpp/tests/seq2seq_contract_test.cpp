// The decoder-side seq2seq contract. What is worth testing here is the failure the
// shape check cannot see: a float16 graph answers [1,T,V] exactly, and reading its
// buffer as `const float*` produces silently wrong logits at the wrong element
// width. Each case below is a graph that would otherwise load and decode happily.

#include <cstdio>
#include <cstdint>
#include <string>
#include <vector>

#include "TextErrors.hpp"
#include "model/Seq2SeqContract.hpp"

using nitro::onnx::text::TextErrorCode;
using nitro::onnx::text::TextException;
using nitro::onnx::text::requireFloat32Logits;
using nitro::onnx::text::requireInt64Ids;

namespace {

int failures = 0;

[[noreturn]] void fail(const std::string& detail) {
  std::fprintf(stderr, "FAIL %s\n", detail.c_str());
  std::exit(1);
}

/** Runs the check and returns the error code it raised, or "" when it passed. */
std::string codeOf(const std::vector<std::int64_t>& shape, ::nitro_onnx::core::DType dtype, std::size_t byteSize,
                   std::size_t positions, std::size_t vocabSize) {
  try {
    requireFloat32Logits("the decoder logits", shape, dtype, byteSize, positions, vocabSize);
  } catch (const TextException& error) {
    return std::string(nitro::onnx::text::textErrorCodeName(error.code()));
  }
  return "";
}

std::string idsCodeOf(::nitro_onnx::core::DType dtype) {
  ::nitro_onnx::core::TensorInfo info;
  info.name = "input_ids";
  info.dtype = dtype;
  info.shape = {-1, -1};
  try {
    requireInt64Ids(info, "encoder");
  } catch (const TextException& error) {
    return std::string(nitro::onnx::text::textErrorCodeName(error.code()));
  }
  return "";
}

void expect(bool ok, const char* what) {
  if (ok) return;
  std::fprintf(stderr, "FAIL %s\n", what);
  ++failures;
}

}  // namespace

int main() {
  const std::vector<std::int64_t> good{1, 3, 32};
  const std::size_t floats = 3 * 32;

  // --- the shape and dtype the decoder is expected to answer -----------------
  expect(codeOf(good, ::nitro_onnx::core::DType::Float32, floats * sizeof(float), 3, 32).empty(),
         "a float32 [1,3,32] tensor backed by 96 floats passes");

  // --- the failure the shape check cannot see -------------------------------
  expect(codeOf(good, ::nitro_onnx::core::DType::Float16, floats * sizeof(std::uint16_t), 3, 32) == "MODEL_CONTRACT_MISMATCH",
         "float16 logits are rejected even though the shape is right");
  // A float16 graph that happens to allocate float32-sized storage is still not a
  // float32 tensor: the values are garbage, so the dtype has to decide alone.
  expect(codeOf(good, ::nitro_onnx::core::DType::Float16, floats * sizeof(float), 3, 32) == "MODEL_CONTRACT_MISMATCH",
         "float16 logits are rejected on the dtype, not on the byte count");
  expect(codeOf(good, ::nitro_onnx::core::DType::Float64, floats * sizeof(double), 3, 32) == "MODEL_CONTRACT_MISMATCH",
         "float64 logits are rejected");

  // --- shape ----------------------------------------------------------------
  expect(codeOf({1, 3, 31}, ::nitro_onnx::core::DType::Float32, floats * sizeof(float), 3, 32) == "MODEL_CONTRACT_MISMATCH",
         "a vocabulary that disagrees with the catalog is rejected");
  expect(codeOf({1, 2, 32}, ::nitro_onnx::core::DType::Float32, floats * sizeof(float), 3, 32) == "MODEL_CONTRACT_MISMATCH",
         "a sequence length that disagrees with the prefix is rejected");
  expect(codeOf({3, 32}, ::nitro_onnx::core::DType::Float32, floats * sizeof(float), 3, 32) == "MODEL_CONTRACT_MISMATCH",
         "a two-dimensional logits tensor is rejected");
  expect(codeOf({2, 3, 32}, ::nitro_onnx::core::DType::Float32, 2 * floats * sizeof(float), 3, 32) == "MODEL_CONTRACT_MISMATCH",
         "a batch of two is rejected: the decoder is fed one sentence");

  // --- buffer size ----------------------------------------------------------
  // Read the pointer, not the shape: a buffer that holds half the floats reads
  // past its end for the rows the decode does not want and for the one it does.
  expect(codeOf(good, ::nitro_onnx::core::DType::Float32, floats * sizeof(float) / 2, 3, 32) == "MODEL_CONTRACT_MISMATCH",
         "a buffer shorter than the shape is rejected");
  expect(codeOf(good, ::nitro_onnx::core::DType::Float32, floats * sizeof(float) * 2, 3, 32) == "MODEL_CONTRACT_MISMATCH",
         "a buffer longer than the shape is rejected");
  expect(codeOf(good, ::nitro_onnx::core::DType::Float32, 0, 3, 32) == "MODEL_CONTRACT_MISMATCH",
         "an empty buffer is rejected");

  // --- ids dtype, checked at load time --------------------------------------
  expect(idsCodeOf(::nitro_onnx::core::DType::Int64).empty(), "int64 ids pass");
  expect(idsCodeOf(::nitro_onnx::core::DType::Int32) == "MODEL_CONTRACT_MISMATCH",
         "int32 ids are rejected at load time, not on the first sentence");
  expect(idsCodeOf(::nitro_onnx::core::DType::Float32) == "MODEL_CONTRACT_MISMATCH", "float32 ids are rejected");

  if (failures != 0) {
    std::fprintf(stderr, "seq2seq_contract_test: %d failure(s)\n", failures);
    return 1;
  }
  std::printf("seq2seq_contract_test: OK\n");
  return 0;
}