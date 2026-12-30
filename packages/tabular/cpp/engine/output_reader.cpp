#include "engine/output_reader.hpp"

#include <cmath>
#include <cstdint>
#include <limits>

#include "TabularErrors.hpp"

namespace nitro::onnx::tabular::engine {

namespace {

[[noreturn]] void reject(TabularErrorCode code, const std::string& message) {
  throw TabularException(code, message);
}

// Multi-class probability sum tolerance: how far the per-row probability vector
// may sit from 1.0 before it is treated as a model contract violation. The
// output is never silently renormalized (§8.2.3).
constexpr double kProbSumTolerance = 1e-2;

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

}  // namespace

std::vector<Prediction> readOutputsBinding(const schema::OutputBinding& output,
                                           const float* data,
                                           const std::vector<int64_t>& shape,
                                           std::size_t expectedRows) {
  if (shape.size() != 2) reject(TabularErrorCode::ModelContractMismatch, "output rank is not 2");
  // A negative dimension would wrap to a huge unsigned value on cast, so reject
  // before converting.
  if (shape[0] < 0 || shape[1] < 0) {
    reject(TabularErrorCode::ModelContractMismatch, "output shape has a negative dimension");
  }
  // On a 32-bit target a positive int64_t may truncate when cast to size_t, so
  // check the size_t range before converting (no-op on 64-bit targets).
  const auto sizeMax = std::numeric_limits<std::size_t>::max();
  if (static_cast<uint64_t>(shape[0]) > sizeMax ||
      static_cast<uint64_t>(shape[1]) > sizeMax) {
    reject(TabularErrorCode::ModelContractMismatch, "output shape dimension exceeds index range");
  }
  const std::size_t rowsCount = static_cast<std::size_t>(shape[0]);
  const std::size_t classes = static_cast<std::size_t>(shape[1]);
  if (rowsCount == 0) {
    reject(TabularErrorCode::ModelContractMismatch, "output batch dimension is zero");
  }
  if (rowsCount != expectedRows) {
    reject(TabularErrorCode::ModelContractMismatch,
           "output batch count (" + std::to_string(rowsCount) + ") does not match input rows (" +
               std::to_string(expectedRows) + ")");
  }
  // Guard the row-major element count against size_t overflow before any
  // row*classes addressing.
  if (classes > std::numeric_limits<std::size_t>::max() / rowsCount) {
    reject(TabularErrorCode::ModelContractMismatch, "output shape element count overflows");
  }
  const std::size_t total = rowsCount * classes;
  if (data == nullptr && total != 0) {
    reject(TabularErrorCode::ModelContractMismatch, "output tensor has no data");
  }

  if (output.task == schema::Task::Forecasting) {
    // §16.4: direct multi-step [N, H]; each window carries one H-step vector.
    const std::size_t horizon = static_cast<std::size_t>(output.horizon);
    if (horizon < 1) reject(TabularErrorCode::ModelContractMismatch, "forecasting output must declare a positive horizon");
    if (classes != horizon) {
      reject(TabularErrorCode::ModelContractMismatch, "forecasting output horizon does not match the output width");
    }
    std::vector<Prediction> predictions;
    predictions.reserve(rowsCount);
    for (std::size_t row = 0; row < rowsCount; ++row) {
      const float* rowData = data + row * classes;
      std::vector<double> values;
      values.reserve(classes);
      for (std::size_t h = 0; h < classes; ++h) {
        if (!std::isfinite(rowData[h])) reject(TabularErrorCode::OutOfRangeOutput, "forecasting value is not finite");
        values.push_back(rowData[h]);
      }
      Prediction prediction;
      prediction.classification = false;
      prediction.forecastValues = std::move(values);
      predictions.push_back(std::move(prediction));
    }
    return predictions;
  }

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
  if (singleColumn) {
    if (classes != 1) {
      reject(TabularErrorCode::ModelContractMismatch, "single-column binary output must have one class column");
    }
  } else if (classes < 2) {
    reject(TabularErrorCode::ModelContractMismatch, "multi-class output must have at least two class columns");
  }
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
      if (std::abs(sum - 1.0) > kProbSumTolerance) {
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
