#include "engine/contract.hpp"

#include <cstdlib>
#include <optional>

#include "TabularErrors.hpp"
#include "nitro_onnx/core/dtype.hpp"

namespace nitro::onnx::tabular::engine {

namespace {

namespace core = ::nitro_onnx::core;

[[noreturn]] void mismatch(const std::string& message) {
  throw TabularException(TabularErrorCode::ModelContractMismatch, "contract: " + message);
}

// Boundary dtypes the tabular binder can encode / decode. float64, int16/uint16,
// int32/uint32, int64 and bool are rejected at load (DtypeCastRejected), not
// surfaced as a Run-stage mismatch: the tabular feature matrix resolves to a
// float-valued row, and these types carry neither a float-passthrough nor a
// schema-declared quantization contract the binder can apply.
std::optional<core::DType> parseDtype(std::string_view value) {
  if (value == "float32") return core::DType::Float32;
  if (value == "float16") return core::DType::Float16;
  if (value == "int8") return core::DType::Int8;
  if (value == "uint8") return core::DType::UInt8;
  return std::nullopt;
}

// Validates the quantization parameters for an int8/uint8 boundary dtype.
// Float32 / float16 carry no scale / zero-point and ignore any declared values.
void checkQuant(const core::DType& dtype, double scale, double zeroPoint,
                const std::string& label, const std::string& bindingName) {
  const std::string where = label + " \"" + bindingName + "\"";
  if (dtype == core::DType::Int8) {
    if (!(scale > 0.0)) mismatch(where + ": int8 scale must be positive");
    if (zeroPoint < -128.0 || zeroPoint > 127.0) {
      mismatch(where + ": int8 zeroPoint must be in [-128, 127]");
    }
  } else if (dtype == core::DType::UInt8) {
    if (!(scale > 0.0)) mismatch(where + ": uint8 scale must be positive");
    if (zeroPoint < 0.0 || zeroPoint > 255.0) {
      mismatch(where + ": uint8 zeroPoint must be in [0, 255]");
    }
  }
}

const core::TensorInfo* findTensor(const std::vector<core::TensorInfo>& infos,
                                   std::string_view name) {
  for (const auto& info : infos) {
    if (info.name == name) return &info;
  }
  return nullptr;
}

// Validates the metadata entry itself before any axis is read: a non-tensor or a
// rank that is not 2D must never reach a `shape[0]` access (that would be UB on
// an empty shape).
void validateInputMeta(const core::TensorInfo& info, std::string_view name) {
  if (!info.isTensor) mismatch("input \"" + std::string(name) + "\" is not a tensor");
  if (info.shape.size() != 2) {
    mismatch("input \"" + std::string(name) + "\" must be two-dimensional [N, F]");
  }
}

// Parses a fixed axis entry ("12"); "-1" / "N" are handled by the caller.
std::int64_t fixedAxis(const std::string& axis) {
  if (axis.empty()) mismatch("shape axis is empty");
  char* end = nullptr;
  const long long value = std::strtoll(axis.c_str(), &end, 10);
  if (end == axis.c_str() || *end != '\0' || value < 0) {
    mismatch("shape axis \"" + axis + "\" is not a non-negative integer");
  }
  return static_cast<std::int64_t>(value);
}

void checkInput(const schema::InputBinding& binding, const core::TensorInfo& info,
                ResolvedContract& contract) {
  if (binding.shape.size() != 2) {
    mismatch("input \"" + binding.name + "\" must be two-dimensional [N, F]");
  }

  const auto dtype = parseDtype(binding.dtype);
  if (!dtype) {
    throw TabularException(TabularErrorCode::DtypeCastRejected,
                           "input \"" + binding.name + "\": unsupported dtype \"" + binding.dtype + "\"");
  }
  if (*dtype != info.dtype) {
    mismatch("input \"" + binding.name + "\" dtype " + binding.dtype + " does not match metadata");
  }
  checkQuant(*dtype, binding.scale, binding.zeroPoint, "input", binding.name);

  // Batch axis (index 0). A static extent of 1 is accepted for the per-row
  // (fixedBatch=1) path; extents >1, 0 or below -1 are rejected at load. The
  // run-time row-count guard for the static path lives in the engine predict.
  const std::int64_t batchAxis = info.shape[0];
  if (batchAxis == -1) {
    contract.dynamicBatch = true;
    contract.fixedBatch = 0;
  } else if (batchAxis == 1) {
    contract.dynamicBatch = false;
    contract.fixedBatch = 1;
  } else {
    throw TabularException(TabularErrorCode::StaticBatchUnsupported,
                           "input \"" + binding.name + "\" batch axis " +
                               std::to_string(batchAxis) + " must be -1 or 1");
  }

  // Feature axis (index 1) must be a fixed extent in P0 (§8.1.1): the metadata
  // feature dimension cannot be dynamic (-1) and must match the declared count.
  const std::string& featureAxis = binding.shape[1];
  if (featureAxis == "N") {
    mismatch("input \"" + binding.name + "\": feature dimension must be fixed");
  }
  const std::int64_t featureCount = fixedAxis(featureAxis);
  if (info.shape[1] != featureCount) {
    mismatch("input \"" + binding.name + "\" feature dimension does not match metadata");
  }
  if (binding.columns.size() != static_cast<size_t>(featureCount)) {
    mismatch("input \"" + binding.name + "\": columns.length must equal the feature dimension");
  }

  contract.inputNames.push_back(binding.name);
}

void checkOutput(const schema::OutputBinding& output, const core::ModelMetadata& metadata,
                 const ResolvedContract& contract) {
  const auto* info = findTensor(metadata.outputs, output.name);
  if (info == nullptr) mismatch("output \"" + output.name + "\" is not in model metadata");
  if (!info->isTensor) mismatch("output \"" + output.name + "\" is not a tensor");

  if (info->shape.size() != 2) {
    mismatch("output \"" + output.name + "\" must be two-dimensional [N, C]");
  }

  // The output batch axis must match the resolved input batch contract: a
  // dynamic input pairs with a dynamic output (-1), a static batch 1 with a
  // static output (1).
  const std::int64_t outputBatch = info->shape[0];
  if (contract.dynamicBatch) {
    if (outputBatch != -1) {
      mismatch("output \"" + output.name + "\" batch axis " + std::to_string(outputBatch) +
               " must be -1 to match the dynamic input batch");
    }
  } else {
    if (outputBatch != 1) {
      mismatch("output \"" + output.name + "\" batch axis " + std::to_string(outputBatch) +
               " must be 1 to match the static input batch");
    }
  }

  const auto dtype = parseDtype(output.dtype);
  if (!dtype) {
    throw TabularException(TabularErrorCode::DtypeCastRejected,
                           "output \"" + output.name + "\": unsupported dtype \"" + output.dtype + "\"");
  }
  if (*dtype != info->dtype) {
    mismatch("output \"" + output.name + "\" dtype " + output.dtype + " does not match metadata");
  }
  checkQuant(*dtype, output.scale, output.zeroPoint, "output", output.name);

  if (output.task == schema::Task::Regression) {
    // M1 requires a fixed output width: the value column cannot be dynamic.
    if (info->shape[1] != 1) {
      mismatch("regression output must have one value column");
    }
    return;
  }

  // Classification: the class axis matches the label count (single-column
  // binary [N,1] is the documented exception, §8.2.1). The output width must be
  // fixed in metadata, not a dynamic -1 axis.
  const bool singleColumn = output.positiveClassIndex.has_value();
  const std::int64_t classes = static_cast<std::int64_t>(output.labels.size());
  if (singleColumn) {
    if (info->shape[1] != 1) {
      mismatch("single-column binary output must have one value column");
    }
  } else if (info->shape[1] != classes) {
    mismatch("output class dimension does not match the labels count");
  }
}

}  // namespace

ResolvedContract resolveContract(const schema::TabularSchema& schema,
                                 const core::ModelMetadata& metadata) {
  ResolvedContract contract;
  bool sawDynamicBatch = false;
  bool sawStaticBatch = false;

  for (const auto& binding : schema.inputs) {
    const auto* info = findTensor(metadata.inputs, binding.name);
    if (info == nullptr) mismatch("input \"" + binding.name + "\" is not in model metadata");
    // Check tensor kind and rank before touching any axis.
    validateInputMeta(*info, binding.name);
    if (info->shape[0] == -1) {
      sawDynamicBatch = true;
    } else {
      sawStaticBatch = true;
    }
    checkInput(binding, *info, contract);
  }

  // §8.1.3: one dynamic-batch input and one static-batch input is not allowed.
  if (sawDynamicBatch && sawStaticBatch) {
    mismatch("inputs must agree on a dynamic or static batch axis");
  }

  checkOutput(schema.output, metadata, contract);
  contract.outputName = schema.output.name;
  return contract;
}

}  // namespace nitro::onnx::tabular::engine
