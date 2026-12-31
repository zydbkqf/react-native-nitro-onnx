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

// Boundary dtypes the tabular binder can encode. Inputs additionally accept a
// plain integer index (Int32 / Int64) for category-id / lookup binding; the
// feature matrix still resolves to a double, and the binder narrows it to an
// integer index with an exact-integer / range check (value_cast.hpp).
// Outputs stay on the float / quantized boundary: the activation / probability
// rules decode the tensor back to a float buffer, and a plain integer output
// carries no usable regression / probability value here.
std::optional<core::DType> parseInputDtype(std::string_view value) {
  if (value == "float32") return core::DType::Float32;
  if (value == "float16") return core::DType::Float16;
  if (value == "int8") return core::DType::Int8;
  if (value == "uint8") return core::DType::UInt8;
  if (value == "int32") return core::DType::Int32;
  if (value == "int64") return core::DType::Int64;
  return std::nullopt;
}

// Output boundary dtypes: float passthrough plus schema-declared int8/uint8
// quantization. float64, int16/uint16, int32/uint32, int64 and bool are rejected
// at load (DtypeCastRejected), not surfaced as a Run-stage mismatch.
std::optional<core::DType> parseOutputDtype(std::string_view value) {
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

// The rank a forecasting input must have: 3 for the sequence layout [N, L, F],
// 2 for the flattened layout [N, L*F] (§16.4.3). Every other task is rank 2.
std::size_t expectedInputRank(const schema::TabularSchema& schema) {
  if (schema.task != schema::Task::Forecasting) return 2;
  return schema.inputLayout == schema::TabularSchema::InputLayout::Flattened ? 2 : 3;
}

// Validates the metadata entry itself before any axis is read: a non-tensor or a
// rank that is not expected must never reach a shape[axis] access (that would be
// UB on an empty shape).
void validateInputMeta(const core::TensorInfo& info, std::string_view name,
                       const schema::TabularSchema& schema) {
  if (!info.isTensor) mismatch("input \"" + std::string(name) + "\" is not a tensor");
  const std::size_t expectedRank = expectedInputRank(schema);
  if (info.shape.size() != expectedRank) {
    mismatch("input \"" + std::string(name) + "\" rank must be " + std::to_string(expectedRank));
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
                const schema::TabularSchema& schema, ResolvedContract& contract) {
  const bool forecasting = schema.task == schema::Task::Forecasting;
  const bool flattened = forecasting &&
                         schema.inputLayout == schema::TabularSchema::InputLayout::Flattened;
  const std::size_t expectedRank = expectedInputRank(schema);
  if (binding.shape.size() != expectedRank) {
    mismatch("input \"" + binding.name + "\" rank must be " + std::to_string(expectedRank));
  }

  const auto dtype = parseInputDtype(binding.dtype);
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

  // Forecasting [N, L, F]: axis 1 is the fixed history length L, axis 2 the
  // fixed feature width F. Other tasks [N, F]: axis 1 is the feature width.
  const std::size_t featureAxis = forecasting && !flattened ? 2 : 1;
  if (forecasting && !flattened) {
    const std::string& lenAxis = binding.shape[1];
    if (lenAxis == "N") mismatch("input \"" + binding.name + "\": history dimension must be fixed");
    const std::int64_t historyLen = fixedAxis(lenAxis);
    if (info.shape[1] != historyLen) {
      mismatch("input \"" + binding.name + "\" history dimension does not match metadata");
    }
  }

  // Feature axis must be a fixed extent in M1 (§8.1.1): the metadata feature
  // dimension cannot be dynamic (-1) and must match the declared count.
  const std::string& featureAxisDecl = binding.shape[featureAxis];
  if (featureAxisDecl == "N") {
    mismatch("input \"" + binding.name + "\": feature dimension must be fixed");
  }
  const std::int64_t featureCount = fixedAxis(featureAxisDecl);
  if (info.shape[featureAxis] != featureCount) {
    mismatch("input \"" + binding.name + "\" feature dimension does not match metadata");
  }
  if (flattened) {
    // Flattened [N, L*F]: the width is the whole window, and the columns list the
    // F positions the binder repeats across the L history steps.
    if (binding.columns.size() == 0 ||
        featureCount != static_cast<std::int64_t>(binding.columns.size()) *
                             static_cast<std::int64_t>(schema.windowLength)) {
      mismatch("input \"" + binding.name +
               "\": flattened width must equal windowLength * columns.length");
    }
  } else if (binding.columns.size() != static_cast<size_t>(featureCount)) {
    mismatch("input \"" + binding.name + "\": columns.length must equal the feature dimension");
  }

  contract.inputNames.push_back(binding.name);
}

void checkOutput(const schema::OutputBinding& output, const core::ModelMetadata& metadata,
                 const ResolvedContract& contract, bool recursive) {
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

  const auto dtype = parseOutputDtype(output.dtype);
  if (!dtype) {
    throw TabularException(TabularErrorCode::DtypeCastRejected,
                           "output \"" + output.name + "\": unsupported dtype \"" + output.dtype + "\"");
  }
  if (*dtype != info->dtype) {
    mismatch("output \"" + output.name + "\" dtype " + output.dtype + " does not match metadata");
  }
  checkQuant(*dtype, output.scale, output.zeroPoint, "output", output.name);

  if (output.task == schema::Task::Forecasting) {
    if (output.horizon < 1) mismatch("forecasting output must declare a positive horizon");
    if (recursive) {
      // §16.4.4: a recursive model advances exactly one step per forward, so the
      // output width is 1 and the declared horizon only drives the loop count.
      if (info->shape[1] != 1) {
        mismatch("recursive forecasting output must be one step wide");
      }
      return;
    }
    // §16.4: direct multi-step output [N, H]; the width must match the declared
    // horizon and be a fixed extent.
    if (info->shape[1] != output.horizon) {
      mismatch("forecasting output horizon does not match metadata");
    }
    return;
  }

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
    validateInputMeta(*info, binding.name, schema);
    if (info->shape[0] == -1) {
      sawDynamicBatch = true;
    } else {
      sawStaticBatch = true;
    }
    checkInput(binding, *info, schema, contract);
  }

  // §8.1.3: one dynamic-batch input and one static-batch input is not allowed.
  if (sawDynamicBatch && sawStaticBatch) {
    mismatch("inputs must agree on a dynamic or static batch axis");
  }

  checkOutput(schema.output, metadata, contract,
              schema.task == schema::Task::Forecasting &&
                  schema.multiStep == schema::TabularSchema::MultiStep::Recursive);
  contract.outputName = schema.output.name;
  return contract;
}

}  // namespace nitro::onnx::tabular::engine
