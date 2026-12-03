// ------------------------------------------------------------------------------
// Argument marshalling shared by the session binding and its tests.
//
// Everything here is a pure function over plain values: no Nitro object, no
// ONNX Runtime. The binding's only remaining job is to hand over ArrayBuffer
// contents, which keeps the part that can be wrong (shape arithmetic, byte
// length agreement, dtype mapping) testable without a runtime.
// ------------------------------------------------------------------------------
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "DTypeMapping.hpp"
#include "nitro_onnx/core/tensor_view.hpp"

namespace margelo::nitro::onnx::vision {

namespace core = nitro_onnx::core;

// A run() argument captured for the worker thread. The bytes are copied out of
// the caller's buffer because a JS-owned ArrayBuffer is only readable from the
// JS thread and may be collected while the thread pool works.
struct StagedInput final {
  std::string name;
  core::DType dtype;
  std::vector<int64_t> shape;

  // Exactly one of these holds the pixels: `bytes` when the source was JS-owned
  // and had to be copied out on the JS thread, `borrowed` when the source is
  // native memory that stays valid as long as `keepAlive` is alive.
  std::vector<uint8_t> bytes;
  const void* borrowed = nullptr;
  std::shared_ptr<ArrayBuffer> keepAlive;

  // Where the tensor's data actually is.
  const void* data() const noexcept { return borrowed != nullptr ? borrowed : bytes.data(); }
  std::size_t dataSize() const noexcept {
    return borrowed != nullptr ? keepAlive->size() : bytes.size();
  }
};

inline std::vector<double> toJsShape(const std::vector<int64_t>& shape) {
  std::vector<double> result;
  result.reserve(shape.size());
  for (int64_t dimension : shape) {
    result.push_back(static_cast<double>(dimension));
  }
  return result;
}

// The largest integer a JS number represents exactly: 2^53 - 1. A shape entry
// beyond it cannot be trusted even if it looks whole.
constexpr double kMaxSafeInteger = 9007199254740991.0;

inline std::vector<int64_t> toCoreShape(const std::vector<double>& shape) {
  std::vector<int64_t> result;
  result.reserve(shape.size());
  for (double dimension : shape) {
    // Test the double, then convert: casting a NaN, an infinity or a value
    // outside int64's range to an integer is undefined behaviour, so a
    // "convert and compare back" check is already too late.
    if (!std::isfinite(dimension)) {
      throw std::invalid_argument("Tensor shape entries must be finite numbers");
    }
    if (dimension < 0.0) {
      throw std::invalid_argument("Tensor shape entries must not be negative");
    }
    if (dimension > kMaxSafeInteger) {
      throw std::invalid_argument("Tensor shape entries must not exceed 2^53 - 1");
    }
    // JS numbers are doubles; a shape entry that is not a whole number is a
    // caller bug, and truncating it silently would build the wrong tensor.
    if (dimension != std::trunc(dimension)) {
      throw std::invalid_argument("Tensor shape entries must be whole numbers");
    }
    result.push_back(static_cast<int64_t>(dimension));
  }
  return result;
}

inline std::string describeShape(const std::vector<int64_t>& shape) {
  std::string result;
  for (size_t i = 0; i < shape.size(); ++i) {
    if (i > 0) {
      result += ",";
    }
    result += std::to_string(shape[i]);
  }
  return result;
}

// One rule for shape arithmetic. core's TensorView owns the checked
// multiplication, so the length this binding promises cannot drift from the one
// run() will accept — and an overflowing shape is rejected here instead of
// arriving as a wrong byte count.
inline std::size_t expectedByteSize(const std::vector<int64_t>& shape, core::DType dtype) {
  core::TensorView probe;
  probe.shape = shape;
  probe.dtype = dtype;
  std::size_t size = 0;
  if (!probe.byteSize(size)) {
    throw std::invalid_argument("shape " + describeShape(shape) + " cannot be sized with dtype " +
                                core::toString(dtype) +
                                " (negative dimension or byte count overflow)");
  }
  return size;
}

inline StagedInput stage(const std::string& name, TensorDType dtype,
                         const std::vector<double>& shape, const void* data, size_t bytes) {
  StagedInput staged;
  staged.name = name;
  staged.dtype = toCoreDType(dtype);
  staged.shape = toCoreShape(shape);

  // Validate here rather than let core reject it later: the message can name
  // the offending tensor, and the caller learns the expected length.
  const size_t expected_bytes = expectedByteSize(staged.shape, staged.dtype);
  if (bytes != expected_bytes) {
    throw std::invalid_argument("Tensor '" + name + "' needs " + std::to_string(expected_bytes) +
                                " bytes for shape [" + describeShape(staged.shape) + "], got " +
                                std::to_string(bytes));
  }

  staged.bytes.resize(bytes);
  if (bytes > 0) {
    std::memcpy(staged.bytes.data(), data, bytes);
  }
  return staged;
}

// A run() argument coming from an ArrayBuffer. A native-owned buffer is
// borrowed: the preprocessed tensor vision just produced stays where it is, so
// the frame does not make a round trip through a copy. A JS-owned buffer is
// copied out here, on the JS thread, because its data() is not readable anywhere
// else and the runtime may hand the memory back while the worker runs.
inline StagedInput stageBuffer(const std::string& name, TensorDType dtype,
                               const std::vector<double>& shape,
                               const std::shared_ptr<ArrayBuffer>& buffer) {
  if (buffer == nullptr) {
    throw std::invalid_argument("tensor \"" + name + "\" has no data");
  }
  if (!buffer->isOwner()) {
    return stage(name, dtype, shape, buffer->data(), buffer->size());
  }

  StagedInput staged;
  staged.name = name;
  staged.dtype = toCoreDType(dtype);
  staged.shape = toCoreShape(shape);
  staged.borrowed = buffer->data();
  staged.keepAlive = buffer;
  // Same agreement check the copy path does, so a native buffer with the wrong
  // length is rejected here rather than inside ONNX Runtime.
  const size_t actual = buffer->size();
  const size_t needed = expectedByteSize(staged.shape, staged.dtype);
  if (actual != needed) {
    throw std::invalid_argument("tensor \"" + name + "\" has " + std::to_string(actual) +
                                " bytes, shape " + describeShape(staged.shape) + " and dtype " +
                                core::toString(staged.dtype) + " need " +
                                std::to_string(needed));
  }
  return staged;
}

}  // namespace margelo::nitro::onnx::vision
