#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "nitro_onnx/core/dtype.hpp"
#include "nitro_onnx/core/export.hpp"

namespace nitro_onnx::core {

class Session;
namespace detail {
struct TensorAccess;
struct TensorImpl;
}

// Move-only handle. The OrtValue handle itself is always owned by Tensor; the
// tensor buffer is not:
//
//   fromData()  borrows the caller's memory, does not copy and does not own it.
//               The caller must keep the buffer alive and unchanged until run()
//               returns. Core never writes it.
//
//   run() output owns the buffer through OrtValue. data() stays valid until the
//               Tensor is destroyed, and only const access is exposed so a
//               caller cannot modify what ONNX Runtime produced.
//
// A moved-from Tensor may only be destroyed or assigned to. Every other call
// throws InvalidArgument instead of dereferencing a null pimpl.
class NITRO_ONNX_CORE_API Tensor {
public:
  Tensor(Tensor&& other) noexcept;
  Tensor& operator=(Tensor&& other) noexcept;

  Tensor(const Tensor&) = delete;
  Tensor& operator=(const Tensor&) = delete;

  ~Tensor();

  // Zero-copy input tensor. Rejects null data unless the tensor is empty,
  // rejects negative dimensions, and requires bytes to equal
  // product(shape) * elementSize(dtype). A scalar is an empty shape; a
  // dimension of 0 is allowed and yields byteSize() == 0.
  static Tensor fromData(const void* data, size_t bytes,
                         const std::vector<int64_t>& shape, DType dtype);

  DType dtype() const;
  const std::vector<int64_t>& shape() const;
  size_t byteSize() const;

  // Borrowed (input) or OrtValue-owned (output) buffer. Null only when
  // byteSize() == 0.
  const void* data() const;

  // Partial copy: copies the first `bytes` bytes of the tensor into dst and
  // throws InvalidArgument when bytes exceeds byteSize(). This is the only way
  // to read an output without depending on the native handle lifetime.
  void copyTo(void* dst, size_t bytes) const;

private:
  friend class Session;
  friend struct detail::TensorAccess;

  Tensor();
  static Tensor adopt(void* ortValue);

  const detail::TensorImpl& live() const;

  std::unique_ptr<detail::TensorImpl> impl_;
};

}  // namespace nitro_onnx::core
