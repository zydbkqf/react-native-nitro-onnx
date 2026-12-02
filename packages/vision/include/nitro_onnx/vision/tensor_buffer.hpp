#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "nitro_onnx/core/dtype.hpp"
#include "nitro_onnx/vision/export.hpp"

namespace nitro_onnx::vision {

// Owns a contiguous, 64-byte aligned tensor buffer. It is a plain native
// object, not a JS wrapper: the bridge is written at the call site so the
// lifetime obligation stays visible.
//
//   auto buffer  = plan.applyToTensor(image);
//   auto tensor  = core::Tensor::fromData(buffer.data(), buffer.byteSize(),
//                                         buffer.shape(), buffer.dtype());
//   auto outputs = session.run({tensor}, ...);   // buffer must outlive this
//
// fromData() borrows, it does not copy, so the TensorBuffer has to stay alive
// until run() returns, including across an async boundary.
class TensorBuffer {
public:
  TensorBuffer() = default;

  static TensorBuffer alloc(const std::vector<std::int64_t>& shape,
                            core::DType dtype = core::DType::Float32);

  bool empty() const noexcept { return owner_ == nullptr; }
  const void* data() const noexcept;
  void* mutableData() noexcept;
  std::size_t byteSize() const noexcept { return byteSize_; }
  const std::vector<std::int64_t>& shape() const noexcept { return shape_; }
  core::DType dtype() const noexcept { return dtype_; }

private:
  std::shared_ptr<void> owner_;
  std::vector<std::int64_t> shape_;
  core::DType dtype_ = core::DType::Float32;
  std::size_t byteSize_ = 0;
};

}  // namespace nitro_onnx::vision
