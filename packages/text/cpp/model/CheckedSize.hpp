#pragma once

#include <cstddef>
#include <limits>
#include <string>
#include <string_view>

#include "TextErrors.hpp"

namespace nitro::onnx::text {

// Dimension arithmetic for tensor sizes, checked instead of wrapped.
//
// Every site below multiplies dimensions by the element size: `rows * sequence *
// dim * sizeof(float)`, `maxNewTokens * vocabSize * sizeof(float)`. On the 32-bit
// Android ABIs this package ships, size_t is 32 bits, so a configuration that
// looks legal - a 32k vocabulary with a 128k token cap - wraps to a small number.
// The wrap does not touch memory by itself; it makes the check meaningless in both
// directions: a budget test that wrapped passes, and a `byteSize != expected` test
// that wrapped throws a mismatch naming a shape nobody computed. That is the class
// of failure these helpers exist to remove, not a live fault in any shipped model.
//
// The code is the caller's, because these sites do not agree on one: a shape that
// disagrees with its own buffer is InferenceFailed, while the logits contract
// (Seq2SeqContract.cpp) reports ModelContractMismatch.

namespace checked_size_detail {

[[noreturn]] inline void overflow(std::string_view what, TextErrorCode code) {
  throw TextException(code, std::string(what) + " overflows size_t, so its shape cannot be checked");
}

}  // namespace checked_size_detail

inline std::size_t checkedProduct(std::string_view what, std::size_t a, std::size_t b, TextErrorCode code) {
  constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();
  if (a != 0 && b > kMax / a) checked_size_detail::overflow(what, code);
  return a * b;
}

inline std::size_t checkedSum(std::string_view what, std::size_t a, std::size_t b, TextErrorCode code) {
  constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();
  if (b > kMax - a) checked_size_detail::overflow(what, code);
  return a + b;
}

// `dimA * dimB * elementSize` for a tensor whose element count is itself a product
// of two dimensions. The common case; three dimensions go through checkedProduct
// for the first pair and then this one.
inline std::size_t checkedTensorBytes(std::string_view what, std::size_t dimA, std::size_t dimB,
                                      std::size_t elementSize, TextErrorCode code) {
  return checkedProduct(what, checkedProduct(what, dimA, dimB, code), elementSize, code);
}

}  // namespace nitro::onnx::text