#include "nitro_onnx/core/tensor_view.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace nitro_onnx::core {

namespace {

std::string describeShape(const std::vector<std::int64_t>& shape) {
  std::string out = "[";
  for (std::size_t i = 0; i < shape.size(); ++i) {
    if (i != 0) {
      out += ",";
    }
    out += std::to_string(shape[i]);
  }
  out += "]";
  return out;
}

}  // namespace

bool TensorView::byteSize(std::size_t& out) const {
  const std::size_t stride = elementSize(dtype);
  if (stride == 0) {
    return false;
  }
  std::size_t total = stride;
  for (const std::int64_t dim : shape) {
    if (dim < 0) {
      return false;
    }
    const std::size_t extent = static_cast<std::size_t>(dim);
    if (extent != 0 && total > static_cast<std::size_t>(-1) / extent) {
      return false;
    }
    total *= extent;
  }
  out = total;
  return true;
}

bool TensorView::validate(std::string& why) const {
  std::size_t expected = 0;
  if (!byteSize(expected)) {
    why = "shape " + describeShape(shape) + " cannot be sized with dtype " +
          toString(dtype) + " (negative dimension or byte count overflow)";
    return false;
  }
  if (bytes != expected) {
    why = "bytes " + std::to_string(bytes) + " != " + std::to_string(expected) +
          " (shape " + describeShape(shape) + " * " + toString(dtype) + ")";
    return false;
  }
  if (data == nullptr && bytes != 0) {
    why = "null data with " + std::to_string(bytes) + " bytes (shape " +
          describeShape(shape) + ")";
    return false;
  }
  return true;
}

}  // namespace nitro_onnx::core
