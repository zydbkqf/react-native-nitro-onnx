#include "nitro_onnx/vision/tensor_buffer.hpp"

#include "internal/allocation_probe.hpp"

#include <new>

#include "nitro_onnx/vision/error.hpp"

namespace nitro_onnx::vision {
namespace {

constexpr std::size_t kTensorAlignment = 64;

std::size_t elementBytes(core::DType dtype) {
  switch (dtype) {
    case core::DType::Float32:
    case core::DType::Int32:
    case core::DType::UInt32:
      return 4;
    case core::DType::Float16:
    case core::DType::Int16:
    case core::DType::UInt16:
      return 2;
    case core::DType::Float64:
    case core::DType::Int64:
      return 8;
    case core::DType::Int8:
    case core::DType::UInt8:
    case core::DType::Bool:
      return 1;
  }
  return 0;
}

struct AlignedDeleter {
  void operator()(void* pointer) const noexcept {
    ::operator delete(pointer, std::align_val_t{kTensorAlignment});
  }
};

}  // namespace

TensorBuffer TensorBuffer::alloc(const std::vector<std::int64_t>& shape, core::DType dtype) {
  internal::noteTensorAllocation();
  const std::size_t elementSize = elementBytes(dtype);
  if (elementSize == 0) {
    throw Error(Error::Code::UnsupportedOperation, "tensor: unsupported element type");
  }
  std::size_t elements = 1;
  for (std::int64_t extent : shape) {
    if (extent <= 0) {
      throw Error(Error::Code::InvalidArgument, "tensor: every shape extent must be positive");
    }
    if (elements > (SIZE_MAX / static_cast<std::size_t>(extent))) {
      throw Error(Error::Code::InvalidArgument, "tensor: shape is too large");
    }
    elements *= static_cast<std::size_t>(extent);
  }
  if (elements > SIZE_MAX / elementSize) {
    throw Error(Error::Code::InvalidArgument, "tensor: byte size overflows size_t");
  }
  const std::size_t bytes = elements * elementSize;

  void* memory = ::operator new(bytes, std::align_val_t{kTensorAlignment});
  TensorBuffer buffer;
  buffer.owner_ = std::shared_ptr<void>(memory, AlignedDeleter{});
  buffer.shape_ = shape;
  buffer.dtype_ = dtype;
  buffer.byteSize_ = bytes;
  return buffer;
}

TensorBuffer TensorBuffer::borrow(void* data, std::size_t bytes,
                                 const std::vector<std::int64_t>& shape, core::DType dtype) {
  if (data == nullptr || bytes == 0) {
    throw Error(Error::Code::InvalidArgument, "tensor: cannot borrow a null or empty buffer");
  }
  TensorBuffer buffer;
  buffer.borrowed_ = data;
  buffer.shape_ = shape;
  buffer.dtype_ = dtype;
  buffer.byteSize_ = bytes;
  return buffer;
}

const void* TensorBuffer::data() const noexcept {
  return owner_ != nullptr ? owner_.get() : borrowed_;
}

void* TensorBuffer::mutableData() noexcept {
  return owner_ != nullptr ? owner_.get() : borrowed_;
}

}  // namespace nitro_onnx::vision
