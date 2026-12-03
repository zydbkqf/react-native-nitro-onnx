#include "SessionObject.hpp"

#include <NitroModules/ArrayBuffer.hpp>

#include <utility>
#include <vector>

#include "TensorMarshalling.hpp"

namespace margelo::nitro::onnx::vision {

namespace {

namespace core = nitro_onnx::core;
using core::Tensor;

std::vector<TensorInfo> toJsInfo(const std::vector<core::TensorInfo>& infos) {
  std::vector<TensorInfo> result;
  result.reserve(infos.size());
  for (const auto& info : infos) {
    if (!info.isTensor) {
      throw std::invalid_argument("Model entry '" + info.name + "' is a " + info.typeName +
                                  ", which this binding does not transport");
    }
    result.push_back(TensorInfo{info.name, fromCoreDType(info.dtype), toJsShape(info.shape)});
  }
  return result;
}

TensorData toJsTensor(const Tensor& tensor, const std::string& name) {
  const size_t bytes = tensor.byteSize();
  // allocate() hands us an owning native buffer, so copyTo() writes straight
  // into the ArrayBuffer the caller will read: no second pass, no borrow.
  auto buffer = ArrayBuffer::allocate(bytes);
  if (bytes > 0) {
    tensor.copyTo(buffer->data(), bytes);
  }
  return TensorData{name, fromCoreDType(tensor.dtype()), toJsShape(tensor.shape()),
                    std::move(buffer)};
}

}  // namespace

SessionObject::SessionObject(std::shared_ptr<core::Session> session)
    // The generated spec uses virtual inheritance, so the intermediate base is
    // ignored and the most-derived class has to name its tag itself.
    : HybridObject(TAG), session_(std::move(session)) {}

const std::shared_ptr<core::Session>& SessionObject::coreSession() const noexcept {
  return session_;
}

std::vector<TensorInfo> SessionObject::getInputs() {
  return toJsInfo(session_->metadata().inputs);
}

std::vector<TensorInfo> SessionObject::getOutputs() {
  return toJsInfo(session_->metadata().outputs);
}

std::vector<std::string> SessionObject::getActiveProviders() {
  return session_->activeProviders();
}

std::shared_ptr<Promise<std::vector<TensorData>>> SessionObject::run(
    const std::vector<TensorData>& inputs,
    const std::optional<std::vector<std::string>>& outputNames) {
  std::vector<StagedInput> staged;
  staged.reserve(inputs.size());
  for (const auto& input : inputs) {
    staged.push_back(
        stageBuffer(input.name, input.dtype, input.shape, input.data));
  }

  return Promise<std::vector<TensorData>>::async(
      [self = shared_cast<SessionObject>(), staged = std::move(staged),
       outputNames = outputNames.value_or(std::vector<std::string>{})]() {
        std::vector<std::string> inputNames;
        inputNames.reserve(staged.size());
        std::vector<Tensor> tensors;
        tensors.reserve(staged.size());
        for (const auto& input : staged) {
          inputNames.push_back(input.name);
          // data() resolves to the borrowed native pointer when there is one,
          // so a vision-produced tensor reaches ONNX Runtime without a copy.
          tensors.push_back(
              Tensor::fromData(input.data(), input.dataSize(), input.shape, input.dtype));
        }

        const std::vector<Tensor> outputs =
            self->session_->run(inputNames, tensors, outputNames);

        // core returns outputs in the order it was asked for them; when the
        // caller names none, that is the model's metadata order.
        std::vector<TensorData> result;
        result.reserve(outputs.size());
        const auto& metadata = self->session_->metadata().outputs;
        for (size_t i = 0; i < outputs.size(); ++i) {
          result.push_back(toJsTensor(outputs[i], outputNames.empty() ? metadata[i].name
                                                                     : outputNames[i]));
        }
        return result;
      });
}

}  // namespace margelo::nitro::onnx::vision
