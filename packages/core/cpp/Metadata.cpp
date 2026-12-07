#include "internal/metadata_internal.hpp"

#include <utility>

#include "internal/api.hpp"
#include "internal/dtype_internal.hpp"
#include "internal/ort_handle.hpp"

namespace nitro_onnx::core::detail {
namespace {

std::string readName(const OrtSession* session, size_t index, bool input,
                     OrtAllocator* allocator) {
  char* raw = nullptr;
  if (input) {
    throwStatus(api().SessionGetInputName(session, index, allocator, &raw),
                Error::Code::SessionCreationFailed, "read input name");
  } else {
    throwStatus(api().SessionGetOutputName(session, index, allocator, &raw),
                Error::Code::SessionCreationFailed, "read output name");
  }
  // Frees the ORT-owned name even when building the std::string throws.
  struct NameGuard {
    OrtAllocator* allocator;
    char* raw;
    ~NameGuard() {
      if (raw != nullptr) {
        (void)api().AllocatorFree(allocator, raw);
      }
    }
  } guard{allocator, raw};
  return std::string(raw != nullptr ? raw : "");
}

TensorInfo readTensorInfo(const OrtTypeInfo* typeInfo, const std::string& name) {
  TensorInfo info;
  info.name = name;

  const OrtTensorTypeAndShapeInfo* typeAndShape = nullptr;
  throwStatus(api().CastTypeInfoToTensorInfo(typeInfo, &typeAndShape),
              Error::Code::SessionCreationFailed, "read type of " + name);
  if (typeAndShape == nullptr) {
    ONNXType onnxType = ONNX_TYPE_UNKNOWN;
    throwStatus(api().GetOnnxTypeFromTypeInfo(typeInfo, &onnxType),
                Error::Code::SessionCreationFailed, "read type of " + name);
    info.isTensor = false;
    info.typeName = onnxTypeName(onnxType);
    return info;
  }

  ONNXTensorElementDataType ortDtype{};
  throwStatus(api().GetTensorElementType(typeAndShape, &ortDtype),
              Error::Code::SessionCreationFailed, "read element type of " + name);
  const auto dtype = dtypeFromOrt(ortDtype);
  if (!dtype.has_value()) {
    throw Error(Error::Code::UnsupportedType,
                "input/output \"" + name + "\" uses an unsupported element type " +
                    std::to_string(static_cast<int>(ortDtype)));
  }
  info.dtype = *dtype;

  size_t rank = 0;
  throwStatus(api().GetDimensionsCount(typeAndShape, &rank),
              Error::Code::SessionCreationFailed, "read rank of " + name);
  info.shape.resize(rank, 0);
  info.symbols.resize(rank);
  if (rank != 0) {
    throwStatus(api().GetDimensions(typeAndShape, info.shape.data(), rank),
                Error::Code::SessionCreationFailed, "read shape of " + name);

    std::vector<const char*> rawSymbols(rank, nullptr);
    throwStatus(api().GetSymbolicDimensions(typeAndShape, rawSymbols.data(), rank),
                Error::Code::SessionCreationFailed, "read symbolic dimensions of " + name);
    for (size_t i = 0; i < rank; ++i) {
      if (rawSymbols[i] != nullptr) {
        info.symbols[i] = rawSymbols[i];
      }
    }
  }
  return info;
}

std::vector<TensorInfo> readTensors(const OrtSession* session, size_t count, bool input,
                                    OrtAllocator* allocator) {
  std::vector<TensorInfo> tensors;
  tensors.reserve(count);
  for (size_t i = 0; i < count; ++i) {
    const std::string name = readName(session, i, input, allocator);
    OrtTypeInfo* rawTypeInfo = nullptr;
    if (input) {
      throwStatus(api().SessionGetInputTypeInfo(session, i, &rawTypeInfo),
                  Error::Code::SessionCreationFailed, "read input type of " + name);
    } else {
      throwStatus(api().SessionGetOutputTypeInfo(session, i, &rawTypeInfo),
                  Error::Code::SessionCreationFailed, "read output type of " + name);
    }
    TypeInfoPtr typeInfo(rawTypeInfo);
    tensors.push_back(readTensorInfo(typeInfo.get(), name));
  }
  return tensors;
}

}  // namespace

ModelMetadata readMetadata(const OrtSession* session) {
  size_t inputCount = 0;
  size_t outputCount = 0;
  throwStatus(api().SessionGetInputCount(session, &inputCount),
              Error::Code::SessionCreationFailed, "count model inputs");
  throwStatus(api().SessionGetOutputCount(session, &outputCount),
              Error::Code::SessionCreationFailed, "count model outputs");

  OrtAllocator* allocator = nullptr;
  throwStatus(api().GetAllocatorWithDefaultOptions(&allocator),
              Error::Code::InternalError, "get default allocator");

  ModelMetadata metadata;
  metadata.inputs = readTensors(session, inputCount, true, allocator);
  metadata.outputs = readTensors(session, outputCount, false, allocator);
  return metadata;
}

}  // namespace nitro_onnx::core::detail
