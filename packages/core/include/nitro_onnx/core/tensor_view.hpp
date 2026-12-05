#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "nitro_onnx/core/dtype.hpp"

namespace nitro_onnx::core {

// A borrowed, dense tensor description. It does not own the bytes: the caller
// keeps them alive and unchanged until the call that consumed this view
// returns. That is the same obligation `Tensor::fromData` documents, hoisted
// into a plain struct so it can cross a package boundary without dragging
// ONNX Runtime's Tensor type along.
//
// Deliberately no `name` and no `stride`:
//  * names belong to the call (`runNative(names, views, ...)`), not to the
//    data; carrying one here invites the idea that a tensor knows its own
//    place in the model.
//  * every producer in this repo (TensorBuffer, core::Tensor) is dense, so a
//    stride field would only create an untested branch.
struct TensorView {
  const void* data = nullptr;
  std::size_t bytes = 0;
  std::vector<std::int64_t> shape;
  DType dtype = DType::Float32;

  // Dense byte size the shape and dtype imply. Returns false when a dimension
  // is negative or the product would overflow, which is also a validation
  // failure: a size that cannot be represented cannot be checked.
  NITRO_ONNX_CORE_API bool byteSize(std::size_t& out) const;

  // Checks dtype, shape, byte count and the null/zero agreement. On failure
  // fills `why` with one readable line naming both sides of the mismatch.
  NITRO_ONNX_CORE_API bool validate(std::string& why) const;

};

}  // namespace nitro_onnx::core
