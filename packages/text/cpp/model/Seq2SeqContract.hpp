#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

#include "nitro_onnx/core/dtype.hpp"
#include "nitro_onnx/core/metadata.hpp"

namespace nitro::onnx::text {

// The decoder side of the seq2seq contract, checked before a single logit is read.
//
// Shape alone cannot carry it: a float16 graph answers with exactly the shape a
// float32 graph would, and casting its buffer to `const float*` both misreads every
// value and walks the memory with the wrong element width. Keeping the check here
// rather than inline in the engine is what lets it run without ONNX Runtime.
//
// Throws TextException(ModelContractMismatch) when the tensor is not
// [1, positions, vocabSize] float32 backed by exactly that many floats.
void requireFloat32Logits(std::string_view what, const std::vector<std::int64_t>& shape, ::nitro_onnx::core::DType dtype,
                          std::size_t byteSize, std::size_t positions, std::size_t vocabSize);

// The ids side of the same contract: both graphs take int64 token ids. An int32
// export loads fine and only fails on the first sentence, so the dtype is checked
// at load time from the metadata.
void requireInt64Ids(const ::nitro_onnx::core::TensorInfo& info, std::string_view what);

}  // namespace nitro::onnx::text