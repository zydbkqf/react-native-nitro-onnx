#include "engine/binder.hpp"

#include <cmath>
#include <limits>

#include "TabularErrors.hpp"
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

const float* asFloat32(const core::Tensor& tensor) {
  if (tensor.dtype() != core::DType::Float32) {
    reject(TabularErrorCode::ModelContractMismatch, "output tensor is not float32");
  }
  return static_cast<const float*>(tensor.data());
}

}  // namespace

std::vector<core::TensorView> buildInputs(const schema::TabularSchema& schema,
                                          const FeatureMatrix& rows,
                                          std::vector<std::vector<float>>& scratch) {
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
    if (rowsCount > kMaxInputElements / featureCount) {
      reject(TabularErrorCode::BatchTooLarge, "binding \"" + binding.name + "\" input size exceeds the limit");
    }
    const std::size_t elementCount = rowsCount * featureCount;
    std::vector<float> buffer(elementCount, 0.0f);

    for (std::size_t row = 0; row < rowsCount; ++row) {
      for (std::size_t col = 0; col < featureCount; ++col) {
        const auto& feature = binding.columns[col];
        const double value = rows.at(row, feature);
        ErrorContext ctx;
        ctx.rowIndex = row;
        ctx.feature = feature;
        ctx.source = RowSource::Rows;
        if (std::isnan(value)) {
          reject(TabularErrorCode::FeatureInvalid,
                 "feature \"" + feature + "\" has no resolved value for row " + std::to_string(row),
                 ctx);
        }
        float converted = 0.0f;
        if (!tryConvertFloat32(value, converted)) {
          reject(TabularErrorCode::NonFiniteValue,
                 "feature \"" + feature + "\" is not finite in float32 for row " +
                     std::to_string(row),
                 ctx);
        }
        buffer[row * featureCount + col] = converted;
      }
    }

    scratch.push_back(std::move(buffer));
    const auto& owned = scratch.back();
    const std::vector<std::int64_t> shape{static_cast<std::int64_t>(rowsCount),
                                          static_cast<std::int64_t>(featureCount)};
    inputs.push_back(core::TensorView{owned.data(), owned.size() * sizeof(float), shape,
                                      core::DType::Float32});
  }
  return inputs;
}

std::vector<Prediction> readOutputs(const schema::OutputBinding& output, const core::Tensor& tensor,
                                    std::size_t expectedRows) {
  const float* data = asFloat32(tensor);
  return readOutputsBinding(output, data, tensor.shape(), expectedRows);
}

}  // namespace nitro::onnx::tabular::engine
