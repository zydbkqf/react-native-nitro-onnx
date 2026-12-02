#include "nitro_onnx/core/tensor.hpp"

#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <utility>

#include "internal/api.hpp"
#include "internal/dtype_internal.hpp"
#include "internal/ort_handle.hpp"
#include "internal/tensor_impl.hpp"

namespace nitro_onnx::core {
namespace {

// ORT copies the memory info into the tensor, but keeping one instance alive
// for the process avoids a create/release pair per input tensor.
const OrtMemoryInfo* cpuMemoryInfo() {
  static const OrtMemoryInfo* info = nullptr;
  static std::once_flag once;
  std::call_once(once, [] {
    OrtMemoryInfo* raw = nullptr;
    detail::throwStatus(detail::api().CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault,
                                                          &raw),
                        Error::Code::InternalError, "create CPU memory info");
    info = raw;
  });
  return info;
}

// Shared by the input and output paths: a general runtime layer cannot assume
// that a model never produces a tensor whose byte size overflows size_t.
size_t checkedByteSize(size_t elements, size_t elementBytes) {
  if (elements != 0 && elementBytes > std::numeric_limits<size_t>::max() / elements) {
    throw Error(Error::Code::InvalidArgument, "tensor byte size overflows size_t");
  }
  return elements * elementBytes;
}

size_t checkedElementCount(const std::vector<int64_t>& shape) {
  size_t elements = 1;
  for (int64_t dimension : shape) {
    if (dimension < 0) {
      throw Error(Error::Code::InvalidArgument,
                  "input tensor shape must not contain negative dimensions");
    }
    const size_t value = static_cast<size_t>(dimension);
    if (value != 0 && elements > std::numeric_limits<size_t>::max() / value) {
      throw Error(Error::Code::InvalidArgument, "input tensor shape overflows element count");
    }
    elements *= value;
  }
  return elements;
}

}  // namespace

Tensor::Tensor() = default;

Tensor::~Tensor() = default;

Tensor::Tensor(Tensor&& other) noexcept = default;

Tensor& Tensor::operator=(Tensor&& other) noexcept = default;

Tensor Tensor::fromData(const void* data, size_t bytes, const std::vector<int64_t>& shape,
                        DType dtype) {
  const size_t elementBytes = elementSize(dtype);
  if (elementBytes == 0) {
    throw Error(Error::Code::InvalidArgument, "unsupported tensor dtype");
  }

  const size_t elements = checkedElementCount(shape);
  size_t expectedBytes = 0;
  expectedBytes = checkedByteSize(elements, elementBytes);

  if (bytes != expectedBytes) {
    throw Error(Error::Code::InvalidArgument,
                "input tensor buffer size " + std::to_string(bytes) + " does not match shape " +
                    std::to_string(expectedBytes) + " bytes");
  }
  if (data == nullptr && expectedBytes != 0) {
    throw Error(Error::Code::InvalidArgument, "input tensor data is null for a non-empty tensor");
  }

  // A zero-element tensor still needs a non-null pointer for ORT.
  static unsigned char emptyBuffer = 0;
  void* buffer = const_cast<void*>(data != nullptr ? data : static_cast<const void*>(&emptyBuffer));

  OrtValue* raw = nullptr;
  detail::throwStatus(detail::api().CreateTensorWithDataAsOrtValue(
                          cpuMemoryInfo(), buffer, expectedBytes, shape.data(), shape.size(),
                          detail::dtypeToOrt(dtype), &raw),
                      Error::Code::InvalidArgument, "create input tensor");
  // make_unique below can throw bad_alloc; the guard releases the ORT handle.
  detail::ValuePtr value(raw);

  Tensor tensor;
  tensor.impl_ = std::make_unique<detail::TensorImpl>();
  tensor.impl_->value = value.release();
  tensor.impl_->dtype = dtype;
  tensor.impl_->shape = shape;
  tensor.impl_->bytes = expectedBytes;
  return tensor;
}

Tensor Tensor::adopt(void* ortValue) {
  detail::ValuePtr guard(static_cast<OrtValue*>(ortValue));

  OrtTypeInfo* rawTypeInfo = nullptr;
  detail::throwStatus(detail::api().GetTypeInfo(guard.get(), &rawTypeInfo),
                      Error::Code::InternalError, "read output type");
  detail::TypeInfoPtr typeInfo(rawTypeInfo);

  const OrtTensorTypeAndShapeInfo* typeAndShape = nullptr;
  detail::throwStatus(detail::api().CastTypeInfoToTensorInfo(typeInfo.get(), &typeAndShape),
                      Error::Code::UnsupportedType, "read output tensor type");
  if (typeAndShape == nullptr) {
    throw Error(Error::Code::UnsupportedType, "output is not a tensor");
  }

  ONNXTensorElementDataType ortDtype{};
  detail::throwStatus(detail::api().GetTensorElementType(typeAndShape, &ortDtype),
                      Error::Code::UnsupportedType, "read output element type");
  const auto dtype = detail::dtypeFromOrt(ortDtype);
  if (!dtype.has_value()) {
    throw Error(Error::Code::UnsupportedType,
                "output element type " + std::to_string(static_cast<int>(ortDtype)) +
                    " is not supported");
  }

  size_t rank = 0;
  detail::throwStatus(detail::api().GetDimensionsCount(typeAndShape, &rank),
                      Error::Code::InternalError, "read output rank");
  std::vector<int64_t> shape(rank, 0);
  if (rank != 0) {
    detail::throwStatus(detail::api().GetDimensions(typeAndShape, shape.data(), rank),
                        Error::Code::InternalError, "read output shape");
  }

  size_t elements = 0;
  detail::throwStatus(detail::api().GetTensorShapeElementCount(typeAndShape, &elements),
                      Error::Code::InternalError, "read output element count");

  Tensor tensor;
  tensor.impl_ = std::make_unique<detail::TensorImpl>();
  tensor.impl_->value = guard.release();
  tensor.impl_->dtype = *dtype;
  tensor.impl_->shape = std::move(shape);
  tensor.impl_->bytes = checkedByteSize(elements, elementSize(*dtype));
  return tensor;
}

const detail::TensorImpl& Tensor::live() const {
  if (impl_ == nullptr) {
    throw Error(Error::Code::InvalidArgument, "tensor was moved from");
  }
  return *impl_;
}

DType Tensor::dtype() const { return live().dtype; }

const std::vector<int64_t>& Tensor::shape() const { return live().shape; }

size_t Tensor::byteSize() const { return live().bytes; }

const void* Tensor::data() const {
  const detail::TensorImpl& impl = live();
  if (impl.value == nullptr) {
    return nullptr;
  }
  void* data = nullptr;
  detail::throwStatus(detail::api().GetTensorMutableData(impl.value, &data),
                      Error::Code::InternalError, "read tensor data");
  return data;
}

void Tensor::copyTo(void* destination, size_t bytes) const {
  const detail::TensorImpl& impl = live();
  if (bytes > impl.bytes) {
    throw Error(Error::Code::InvalidArgument, "copy size " + std::to_string(bytes) +
                                                   " exceeds tensor size " +
                                                   std::to_string(impl.bytes));
  }
  if (bytes == 0) {
    return;
  }
  if (destination == nullptr) {
    throw Error(Error::Code::InvalidArgument, "copy destination is null");
  }
  std::memcpy(destination, data(), bytes);
}

}  // namespace nitro_onnx::core
