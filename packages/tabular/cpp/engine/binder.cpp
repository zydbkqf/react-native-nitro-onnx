#include "engine/binder.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "TabularErrors.hpp"
#include "engine/forecast.hpp"
#include "engine/quant_codec.hpp"
#include "engine/value_cast.hpp"
#include "engine/output_reader.hpp"
#include "nitro_onnx/core/dtype.hpp"

namespace nitro::onnx::tabular::engine {

namespace {

namespace core = ::nitro_onnx::core;

// Upper bound on input elements per binding, so a malformed batch cannot drive
// an oversized allocation before the run reaches the model. The cross-binding
// element / byte total cap is enforced at the engine admission layer
// (batch_limit.hpp); this per-binding check stays as a self-contained guard.
constexpr std::size_t kMaxInputElements = std::size_t(1) << 28;

[[noreturn]] void reject(TabularErrorCode code, const std::string& message, ErrorContext context = {}) {
  throw TabularException(code, message, std::move(context));
}

// The contract (resolveContract) already rejects any dtype outside the
// boundary whitelist before the binder is reached, so this string->DType map
// only re-derives the approved value; an unknown string can no longer surface
// here as a silent float32 buffer.
core::DType parseBoundaryDtype(std::string_view value) noexcept {
  if (value == "float16") return core::DType::Float16;
  if (value == "int8") return core::DType::Int8;
  if (value == "uint8") return core::DType::UInt8;
  if (value == "int32") return core::DType::Int32;
  if (value == "int64") return core::DType::Int64;
  return core::DType::Float32;
}

// Writes one encoded element into the byte buffer at `byteOffset`. The caller
// has already rejected NaN / non-finite values; float32 overflow was checked in
// the float32 branch of the caller.
void encodeElement(std::vector<std::uint8_t>& bytes, std::size_t byteOffset,
                   core::DType dtype, double value, double scale, double zeroPoint) {
  switch (dtype) {
    case core::DType::Float32: {
      const float out = static_cast<float>(value);
      std::memcpy(bytes.data() + byteOffset, &out, sizeof(out));
      break;
    }
    case core::DType::Float16: {
      const float f = static_cast<float>(value);
      const std::uint16_t half = floatToHalf(f);
      std::memcpy(bytes.data() + byteOffset, &half, sizeof(half));
      break;
    }
    case core::DType::Int8: {
      const std::int32_t code = quantizeInt(value, scale, zeroPoint, -128, 127);
      const auto q = static_cast<std::int8_t>(code);
      std::memcpy(bytes.data() + byteOffset, &q, sizeof(q));
      break;
    }
    case core::DType::UInt8: {
      const std::int32_t code = quantizeInt(value, scale, zeroPoint, 0, 255);
      const auto q = static_cast<std::uint8_t>(code);
      std::memcpy(bytes.data() + byteOffset, &q, sizeof(q));
      break;
    }
    case core::DType::Int32: {
      const auto code = static_cast<std::int32_t>(value);
      std::memcpy(bytes.data() + byteOffset, &code, sizeof(code));
      break;
    }
    case core::DType::Int64: {
      const auto code = static_cast<std::int64_t>(value);
      std::memcpy(bytes.data() + byteOffset, &code, sizeof(code));
      break;
    }
    default:
      break;
  }
}

}  // namespace

std::vector<core::TensorView> buildInputs(const schema::TabularSchema& schema,
                                          const FeatureMatrix& rows,
                                          std::vector<std::vector<std::uint8_t>>& scratch) {
  const std::size_t rowsCount = rows.rowCount();
  std::vector<core::TensorView> inputs;
  inputs.reserve(schema.inputs.size());
  scratch.clear();
  scratch.reserve(schema.inputs.size());

  for (const auto& binding : schema.inputs) {
    const std::size_t featureCount = binding.columns.size();
    if (featureCount == 0) {
      reject(TabularErrorCode::ModelContractMismatch, "binding \"" + binding.name + "\" has no columns");
    }
    // §16.4 forecasting: the resolved position matrix holds T ordered positions;
    // the binder slices it into [N, L] windows of `featureCount` columns. Every
    // other task stays [N, F]. A passthrough schema takes the caller's own
    // non-overlapping layout instead of deriving overlapping windows.
    const bool forecasting = schema.task == schema::Task::Forecasting;
    const std::size_t historyLen = forecasting ? static_cast<std::size_t>(schema.windowLength) : 1;
    std::vector<std::size_t> starts;
    std::size_t windowCount = rowsCount;
    if (forecasting) {
      if (schema.windowing == schema::TabularSchema::Windowing::Passthrough) {
        starts = forecastingPassthroughStarts(rowsCount, historyLen);
      } else {
        starts = forecastingWindowStarts(rowsCount, historyLen,
                                         static_cast<std::size_t>(schema.stride));
      }
      windowCount = starts.size();
    }
    if (windowCount > kMaxInputElements / (historyLen * featureCount)) {
      reject(TabularErrorCode::BatchTooLarge, "binding \"" + binding.name + "\" input size exceeds the limit");
    }
    const std::size_t elementCount = windowCount * historyLen * featureCount;
    const core::DType dtype = parseBoundaryDtype(binding.dtype);
    const std::size_t elemBytes = core::elementSize(dtype);
    if (elementCount > std::numeric_limits<std::size_t>::max() / elemBytes) {
      reject(TabularErrorCode::BatchTooLarge, "binding \"" + binding.name + "\" input bytes overflow");
    }
    const std::size_t byteCount = elementCount * elemBytes;

    std::vector<std::uint8_t> buffer(byteCount, 0);
    for (std::size_t n = 0; n < windowCount; ++n) {
      for (std::size_t l = 0; l < historyLen; ++l) {
        const std::size_t sourceRow = forecasting ? starts[n] + l : n;
        for (std::size_t col = 0; col < featureCount; ++col) {
          const auto& feature = binding.columns[col];
          const double value = rows.at(sourceRow, feature);
          ErrorContext ctx;
          ctx.rowIndex = sourceRow;
          ctx.feature = feature;
          ctx.source = RowSource::Rows;
          if (std::isnan(value)) {
            reject(TabularErrorCode::FeatureInvalid,
                   "feature \"" + feature + "\" has no resolved value for row " + std::to_string(sourceRow),
                   ctx);
          }
          if (!std::isfinite(value)) {
            reject(TabularErrorCode::NonFiniteValue,
                   "feature \"" + feature + "\" is not finite for row " + std::to_string(sourceRow),
                   ctx);
          }
          // float32 still goes through the overflow helper; other dtypes are finite.
          if (dtype == core::DType::Float32) {
            float converted = 0.0f;
            if (!tryConvertFloat32(value, converted)) {
              reject(TabularErrorCode::NonFiniteValue,
                     "feature \"" + feature + "\" is not finite in float32 for row " +
                         std::to_string(sourceRow),
                     ctx);
            }
          } else if (dtype == core::DType::Int32) {
            std::int32_t converted = 0;
            if (!tryConvertInt32(value, converted)) {
              reject(TabularErrorCode::FeatureInvalid,
                     "feature \"" + feature + "\" is not a valid int32 index for row " +
                         std::to_string(sourceRow),
                     ctx);
            }
          } else if (dtype == core::DType::Int64) {
            std::int64_t converted = 0;
            if (!tryConvertInt64(value, converted)) {
              reject(TabularErrorCode::FeatureInvalid,
                     "feature \"" + feature + "\" is not a valid int64 index for row " +
                         std::to_string(sourceRow),
                     ctx);
            }
          }
          const std::size_t elementIndex = n * historyLen * featureCount + l * featureCount + col;
          encodeElement(buffer, elementIndex * elemBytes, dtype, value, binding.scale,
                        binding.zeroPoint);
        }
      }
    }

    scratch.push_back(std::move(buffer));
    const auto& owned = scratch.back();
    std::vector<std::int64_t> shape;
    if (forecasting && schema.inputLayout == schema::TabularSchema::InputLayout::Sequence) {
      shape = {static_cast<std::int64_t>(windowCount), static_cast<std::int64_t>(historyLen),
               static_cast<std::int64_t>(featureCount)};
    } else if (forecasting && schema.inputLayout == schema::TabularSchema::InputLayout::PerStep) {
      // Per-step layout: the same N*L rows the sequence layout builds, but bound as
      // a flat [(N*L), F] batch so a step model sees one time step per row.
      shape = {static_cast<std::int64_t>(windowCount * historyLen),
               static_cast<std::int64_t>(featureCount)};
    } else if (forecasting) {
      // Flattened layout: the model takes [N, L*F] and flattens the window itself.
      shape = {static_cast<std::int64_t>(windowCount),
               static_cast<std::int64_t>(historyLen * featureCount)};
    } else {
      shape = {static_cast<std::int64_t>(windowCount), static_cast<std::int64_t>(featureCount)};
    }
    inputs.push_back(core::TensorView{owned.data(), owned.size(), shape, dtype});
  }
  return inputs;
}

std::vector<Prediction> readOutputs(const schema::OutputBinding& output, const core::Tensor& tensor,
                                    std::size_t expectedRows) {
  const core::DType dtype = tensor.dtype();
  const auto& shape = tensor.shape();
  const std::size_t elemBytes = core::elementSize(dtype);
  // Count elements from the owned byte size rather than the shape product: the
  // batch axis may be dynamic (-1), which must not collapse the count to zero.
  const std::size_t elementCount = elemBytes == 0 ? 0 : tensor.byteSize() / elemBytes;

  // Decode the boundary dtype back to a float buffer; the activation /
  // probability rules in readOutputsBinding stay dtype-agnostic on float.
  std::vector<float> decoded;
  const float* data = nullptr;
  if (dtype == core::DType::Float32) {
    data = static_cast<const float*>(tensor.data());
  } else {
    decoded.resize(elementCount, 0.0f);
    const std::uint8_t* raw = static_cast<const std::uint8_t*>(tensor.data());
    for (std::size_t i = 0; i < elementCount; ++i) {
      switch (dtype) {
        case core::DType::Float16: {
          std::uint16_t half = 0;
          std::memcpy(&half, raw + i * sizeof(half), sizeof(half));
          decoded[i] = halfToFloat(half);
          break;
        }
        case core::DType::Int8: {
          std::int8_t q = 0;
          std::memcpy(&q, raw + i * sizeof(q), sizeof(q));
          decoded[i] = static_cast<float>(dequantizeInt(q, output.scale, output.zeroPoint));
          break;
        }
        case core::DType::UInt8: {
          std::uint8_t q = 0;
          std::memcpy(&q, raw + i * sizeof(q), sizeof(q));
          decoded[i] = static_cast<float>(dequantizeInt(q, output.scale, output.zeroPoint));
          break;
        }
        default:
          break;
      }
    }
    data = decoded.data();
  }
  return readOutputsBinding(output, data, shape, expectedRows);
}

}  // namespace nitro::onnx::tabular::engine
