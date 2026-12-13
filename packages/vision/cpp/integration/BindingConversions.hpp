#pragma once

// Conversions between the generated spec types and the native ones, in a header
// so they can be tested without a Nitro runtime. The module implementation and
// the test share this, which is why a mapping cannot drift from what ships.

#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "nitrogen/generated/shared/c++/TensorDType.hpp"

#include "nitro_onnx/core/dtype.hpp"
#include "nitro_onnx/vision/image_buffer.hpp"
#include "nitro_onnx/vision/image_view.hpp"
#include "nitro_onnx/vision/native_access.hpp"

namespace margelo::nitro::onnx::vision {

// The generated enum is per package, so this package keeps its own row for every
// element type rather than reaching into the session's enum.
inline TensorDType toJsDType(nitro_onnx::core::DType dtype) {
  using DType = nitro_onnx::core::DType;
  switch (dtype) {
    case DType::Float32:
      return TensorDType::FLOAT32;
    case DType::Float16:
      return TensorDType::FLOAT16;
    case DType::Float64:
      return TensorDType::FLOAT64;
    case DType::Int8:
      return TensorDType::INT8;
    case DType::UInt8:
      return TensorDType::UINT8;
    case DType::Int16:
      return TensorDType::INT16;
    case DType::UInt16:
      return TensorDType::UINT16;
    case DType::Int32:
      return TensorDType::INT32;
    case DType::UInt32:
      return TensorDType::UINT32;
    case DType::Int64:
      return TensorDType::INT64;
    case DType::Bool:
      return TensorDType::BOOL;
  }
  throw std::runtime_error("output dtype " + std::string(nitro_onnx::core::toString(dtype)) +
                           " has no JavaScript representation");
}

inline std::vector<double> toJsShape(const std::vector<std::int64_t>& shape) {
  std::vector<double> result;
  result.reserve(shape.size());
  for (std::int64_t dimension : shape) {
    result.push_back(static_cast<double>(dimension));
  }
  return result;
}

// A JS-owned image can only be read from the JS thread, and the worker must not
// touch it. Snapshotting into a buffer this package owns is the one copy paid to
// make the frame thread-safe; the copy is row-wise because the source rows may be
// padded by the platform's stride.
inline std::shared_ptr<nitro_onnx::vision::NativeImage> snapshot(
    const nitro_onnx::vision::NativeImage& image) {
  namespace nv = nitro_onnx::vision;
  const nv::ImageView& view = image.view();
  nv::ImageBuffer buffer = nv::ImageBuffer::alloc(view.width, view.height, view.format);
  const nv::MutableImageView target = buffer.mutableView();
  for (std::uint8_t plane = 0; plane < view.planeCount; ++plane) {
    const auto& source = view.planes[plane];
    const auto& destination = target.planes[plane];
    const std::size_t rowBytes = static_cast<std::size_t>(source.width) * source.pixelStride;
    for (std::int32_t row = 0; row < source.height; ++row) {
      std::memcpy(destination.data + static_cast<std::size_t>(row) * destination.rowStride,
                  source.data + static_cast<std::size_t>(row) * source.rowStride, rowBytes);
    }
  }
  return nv::nativeImage(std::make_shared<const nv::ImageBuffer>(std::move(buffer)));
}

}  // namespace margelo::nitro::onnx::vision
