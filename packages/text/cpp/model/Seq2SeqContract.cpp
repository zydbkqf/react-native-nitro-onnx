#include "model/Seq2SeqContract.hpp"

#include <string>

#include "TextErrors.hpp"
#include "model/CheckedSize.hpp"

namespace nitro::onnx::text {

namespace {

[[noreturn]] void contractMismatch(const std::string& detail) {
  throw TextException(TextErrorCode::ModelContractMismatch, detail);
}

}  // namespace

void requireFloat32Logits(std::string_view what, const std::vector<std::int64_t>& shape, ::nitro_onnx::core::DType dtype,
                          std::size_t byteSize, std::size_t positions, std::size_t vocabSize) {
  const std::string name(what);
  if (dtype != ::nitro_onnx::core::DType::Float32) {
    contractMismatch(name + " must be float32, the graph returned " + ::nitro_onnx::core::toString(dtype));
  }
  if (shape.size() != 3 || shape[0] != 1 || shape[1] != static_cast<std::int64_t>(positions) ||
      shape[2] != static_cast<std::int64_t>(vocabSize)) {
    contractMismatch(name + " must be [1," + std::to_string(positions) + "," + std::to_string(vocabSize) +
                     "]");
  }
  // The shape says how many floats to read; the buffer has to hold them. A short
  // buffer would read past the end, a long one means the shape is not describing
  // this tensor.
  const std::size_t expected = checkedTensorBytes(name + " shape", positions, vocabSize, sizeof(float),
                                                 TextErrorCode::ModelContractMismatch);
  if (byteSize != expected) {
    contractMismatch(name + " holds " + std::to_string(byteSize) + " bytes, its shape needs " +
                     std::to_string(expected));
  }
}

void requireInt64Ids(const ::nitro_onnx::core::TensorInfo& info, std::string_view what) {
  if (info.dtype == ::nitro_onnx::core::DType::Int64) return;
  contractMismatch("'" + info.name + "' must be int64 token ids, the " + std::string(what) + " graph declares " +
                   ::nitro_onnx::core::toString(info.dtype));
}

}  // namespace nitro::onnx::text