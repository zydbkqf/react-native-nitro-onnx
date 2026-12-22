#include "engine/binder.hpp"

#include <cmath>
#include <limits>

#include "TabularErrors.hpp"
#include "nitro_onnx/core/dtype.hpp"

namespace nitro::onnx::tabular::engine {

namespace {

namespace core = ::nitro_onnx::core;

// Upper bound on input elements per binding, so a malformed batch cannot drive
// an oversized allocation before the run reaches the model.
constexpr std::size_t kMaxInputElements = std::size_t(1) << 28;

[[noreturn]] void reject(TabularErrorCode code, const std::string& message) {
  throw TabularException(code, message);
}

float sigmoid(float x) {
  if (x >= 0.0f) {
    const float e = std::exp(-x);
    return 1.0f / (1.0f + e);
  }
  const float e = std::exp(x);
  return e / (1.0f + e);
}

void requireFiniteLogits(const float* begin, std::size_t count, const std::string& what) {
  for (std::size_t i = 0; i < count; ++i) {
    if (!std::isfinite(begin[i])) {
      reject(TabularErrorCode::OutOfRangeOutput, what + " contains a non-finite logit");
    }
  }
}

std::vector<double> softmax(const float* begin, std::size_t count) {
  requireFiniteLogits(begin, count, "softmax input");
  float max = -std::numeric_limits<float>::infinity();
  for (std::size_t i = 0; i < count; ++i) max = std::max(max, begin[i]);
  double sum = 0.0;
  std::vector<double> out(count);
  for (std::size_t i = 0; i < count; ++i) {
    out[i] = std::exp(static_cast<double>(begin[i] - max));
    sum += out[i];
  }
  for (auto& value : out) value /= sum;
  return out;
}

const float* asFloat32(const core::Tensor& tensor) {
  if (tensor.dtype() != core::DType::Float32) {
    reject(TabularErrorCode::ModelContractMismatch, "output tensor is not float32");
  }
  return static_cast<const float*>(tensor.data());
}

}  // namespace

std::vector<core::TensorView> buildInputs(const schema::TabularSchema& schema,
                                          const std::vector<FeatureRow>& rows,
                                          std::vector<std::vector<float>>& scratch) {
  const std::size_t rowsCount = rows.size();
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
        const auto found = rows[row].find(feature);
        if (found == rows[row].end()) {
          reject(TabularErrorCode::FeatureInvalid,
                 "feature \"" + feature + "\" has no resolved value for row " + std::to_string(row));
        }
        const double value = found->second;
        if (!std::isfinite(value)) {
          reject(TabularErrorCode::NonFiniteValue,
                 "feature \"" + feature + "\" is not finite for row " + std::to_string(row));
        }
        // A finite double can still overflow float32 to Infinity; check the
        // converted value, not the source double, before handing it to ORT.
        const float converted = static_cast<float>(value);
        if (!std::isfinite(converted)) {
          reject(TabularErrorCode::NonFiniteValue,
                 "feature \"" + feature + "\" overflows float32 for row " + std::to_string(row));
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
  const auto& shape = tensor.shape();
  if (shape.size() != 2) reject(TabularErrorCode::ModelContractMismatch, "output rank is not 2");
  const std::size_t rowsCount = static_cast<std::size_t>(shape[0]);
  if (rowsCount != expectedRows) {
    reject(TabularErrorCode::ModelContractMismatch,
           "output batch count (" + std::to_string(rowsCount) + ") does not match input rows (" +
               std::to_string(expectedRows) + ")");
  }
  const std::size_t classes = static_cast<std::size_t>(shape[1]);
  const float* data = asFloat32(tensor);

  if (output.task == schema::Task::Regression) {
    if (output.activation != schema::Activation::Identity) {
      reject(TabularErrorCode::ModelContractMismatch, "regression output must use identity activation");
    }
    if (classes != 1) {
      reject(TabularErrorCode::ModelContractMismatch, "regression output must have one value column");
    }
    std::vector<Prediction> predictions;
    predictions.reserve(rowsCount);
    for (std::size_t row = 0; row < rowsCount; ++row) {
      const double value = data[row * classes];
      if (!std::isfinite(value)) reject(TabularErrorCode::OutOfRangeOutput, "regression value is not finite");
      Prediction prediction;
      prediction.classification = false;
      prediction.value = value;
      predictions.push_back(std::move(prediction));
    }
    return predictions;
  }

  const bool singleColumn = output.positiveClassIndex.has_value();
  std::vector<Prediction> predictions;
  predictions.reserve(rowsCount);

  for (std::size_t row = 0; row < rowsCount; ++row) {
    const float* rowData = data + row * classes;
    std::vector<double> probabilities;

    // Dispatch on the declared activation, not on kind alone. The load-time
    // whitelist keeps the kind × activation pairs legal; here each branch also
    // re-checks that the kind matches the activation it executes, so a declared
    // output cannot drift from the actual run path.
    if (singleColumn) {
      float p = rowData[0];
      if (output.activation == schema::Activation::Sigmoid) {
        if (output.kind != schema::OutputKind::Logits) {
          reject(TabularErrorCode::ModelContractMismatch, "sigmoid activation requires logits kind");
        }
        requireFiniteLogits(&p, 1, "binary logit");
        p = sigmoid(p);
      } else if (output.activation == schema::Activation::Identity) {
        if (output.kind != schema::OutputKind::Probabilities) {
          reject(TabularErrorCode::ModelContractMismatch, "identity activation requires probabilities kind");
        }
        if (!std::isfinite(p)) reject(TabularErrorCode::OutOfRangeOutput, "binary probability is not finite");
      } else {
        reject(TabularErrorCode::ModelContractMismatch,
               "single-column binary output must use sigmoid or identity activation");
      }
      if (!(p >= 0.0f && p <= 1.0f)) {
        reject(TabularErrorCode::OutOfRangeOutput, "binary probability is outside [0,1]");
      }
      const int positive = *output.positiveClassIndex;
      probabilities.resize(2, 0.0);
      probabilities[positive] = p;
      probabilities[1 - positive] = 1.0 - p;
    } else {
      if (output.activation == schema::Activation::Softmax) {
        if (output.kind != schema::OutputKind::Logits) {
          reject(TabularErrorCode::ModelContractMismatch, "softmax activation requires logits kind");
        }
        probabilities = softmax(rowData, classes);
      } else if (output.activation == schema::Activation::Identity) {
        if (output.kind != schema::OutputKind::Probabilities) {
          reject(TabularErrorCode::ModelContractMismatch, "identity activation requires probabilities kind");
        }
        probabilities.reserve(classes);
        for (std::size_t i = 0; i < classes; ++i) probabilities.push_back(rowData[i]);
      } else {
        reject(TabularErrorCode::ModelContractMismatch,
               "multi-column output must use softmax or identity activation");
      }
      double sum = 0.0;
      for (const double probability : probabilities) {
        if (!std::isfinite(probability)) {
          reject(TabularErrorCode::OutOfRangeOutput, "class probability is not finite");
        }
        if (probability < 0.0 || probability > 1.0) {
          reject(TabularErrorCode::OutOfRangeOutput, "class probability is outside [0,1]");
        }
        sum += probability;
      }
      const double tolerance = 1e-2;
      if (std::abs(sum - 1.0) > tolerance) {
        reject(TabularErrorCode::OutOfRangeOutput, "class probabilities do not sum to 1");
      }
    }

    std::size_t best = 0;
    for (std::size_t i = 1; i < probabilities.size(); ++i) {
      if (probabilities[i] > probabilities[best]) best = i;
    }

    Prediction prediction;
    prediction.classification = true;
    prediction.classIndex = static_cast<int>(best);
    prediction.label = best < output.labels.size() ? output.labels[best] : std::string();
    prediction.probabilities = std::move(probabilities);
    predictions.push_back(std::move(prediction));
  }
  return predictions;
}

}  // namespace nitro::onnx::tabular::engine
