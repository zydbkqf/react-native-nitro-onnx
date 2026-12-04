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
class NITRO_ONNX_VISION_API TensorBuffer {
public:
  TensorBuffer() = default;

  static TensorBuffer alloc(const std::vector<std::int64_t>& shape,
                            core::DType dtype = core::DType::Float32);

  // Non-owning view over somebody else's memory: the JavaScript ArrayBuffer a
  // `processInto` call writes into, a surface another module allocated. The
  // caller keeps it alive and unmodified for the duration of the call; nothing
  // is copied and nothing is freed.
  static TensorBuffer borrow(void* data, std::size_t bytes,
                             const std::vector<std::int64_t>& shape,
                             core::DType dtype = core::DType::Float32);

  bool empty() const noexcept { return byteSize_ == 0; }
  const void* data() const noexcept;
  void* mutableData() noexcept;
  std::size_t byteSize() const noexcept { return byteSize_; }
  const std::vector<std::int64_t>& shape() const noexcept { return shape_; }
  core::DType dtype() const noexcept { return dtype_; }

private:
  std::shared_ptr<void> owner_;
  // Separate from owner_ because a borrowed buffer has memory but no owner.
  void* borrowed_ = nullptr;
  std::vector<std::int64_t> shape_;
  core::DType dtype_ = core::DType::Float32;
  std::size_t byteSize_ = 0;
};

}  // namespace nitro_onnx::vision
