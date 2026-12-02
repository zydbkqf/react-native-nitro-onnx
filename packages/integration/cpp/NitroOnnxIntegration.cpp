#include "NitroOnnxIntegration.hpp"

#include <NitroModules/ArrayBuffer.hpp>

#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "nitro_onnx/core/native_api_version.hpp"
#include "nitro_onnx/integration/native_run_on_image.hpp"
#include "nitro_onnx/session/native_session.hpp"
#include "nitro_onnx/vision/native_bridge.hpp"
#include "nitro_onnx/vision/tensor_buffer.hpp"

#include "BindingConversions.hpp"

namespace margelo::nitro::onnx::integration {

namespace core = nitro_onnx::core;
namespace nv = nitro_onnx::vision;
namespace ns = nitro_onnx::session;

namespace {

std::runtime_error reject(std::string message) { return std::runtime_error(std::move(message)); }

}  // namespace

std::shared_ptr<Promise<RunOnImageResult>> NitroOnnxIntegration::run(
    const std::shared_ptr<margelo::nitro::onnx::session::HybridSessionSpec>& session,
    const std::shared_ptr<margelo::nitro::onnx::vision::HybridImagePipelineSpec>& pipeline,
    const std::shared_ptr<margelo::nitro::onnx::vision::HybridImageSpec>& image,
    const std::string& inputName, const std::vector<std::string>& outputNames) {
  // Everything that touches the arguments happens here, on the JS thread: the
  // handles are borrowed, and a Host image is snapshotted before the worker can
  // ever see it.
  const std::shared_ptr<ns::NativeSession> nativeSession =
      ns::nativeSession(session);
  if (nativeSession == nullptr) {
    return Promise<RunOnImageResult>::rejected(std::make_exception_ptr(reject(
        "run: the session was not created by @react-native-nitro-onnx/session")));
  }
  if (std::strcmp(nativeSession->apiVersion(), core::nativeApiVersion()) != 0) {
    return Promise<RunOnImageResult>::rejected(std::make_exception_ptr(
        reject("run: session was built against native API " +
               std::string(nativeSession->apiVersion()) + ", this package against " +
               core::nativeApiVersion() + "; rebuild both")));
  }

  const std::shared_ptr<nv::NativePipeline> nativePipeline =
      nv::nativePipeline(pipeline);
  if (nativePipeline == nullptr) {
    return Promise<RunOnImageResult>::rejected(std::make_exception_ptr(
        reject("run: the pipeline was not created by @react-native-nitro-onnx/vision")));
  }
  if (!nativePipeline->usable()) {
    return Promise<RunOnImageResult>::rejected(std::make_exception_ptr(
        reject("run: initialize the pipeline before the first frame")));
  }

  std::shared_ptr<nv::NativeImage> nativeImage = nv::nativeImage(image);
  if (nativeImage == nullptr) {
    return Promise<RunOnImageResult>::rejected(std::make_exception_ptr(
        reject("run: the image was not created by @react-native-nitro-onnx/vision")));
  }
  if (nativeImage->hosting() == nv::PixelHosting::Host) {
    nativeImage = snapshot(*nativeImage);
  }

  const std::string input = inputName;
  return Promise<RunOnImageResult>::async(
      [nativeSession, nativePipeline, nativeImage, input, outputNames]() {
        // Per call, not per module: concurrent frames would otherwise overwrite
        // each other's destination while ONNX Runtime is still reading it.
        const nv::ImageOutputSpec& output = nativePipeline->output();
        nv::TensorBuffer scratch = nv::TensorBuffer::alloc(output.shape, output.dtype);

        const nitro_onnx::integration::NativeRunOnImageOptions options{input, outputNames};
        auto result = nitro_onnx::integration::runOnImage(*nativePipeline, *nativeImage, scratch,
                                                         *nativeSession, options);
        if (const auto* error = std::get_if<core::NativeError>(&result)) {
          throw reject(error->message);
        }

        std::vector<core::Tensor> tensors =
            std::get<std::vector<core::Tensor>>(std::move(result));
        const std::vector<core::TensorInfo>& declared = nativeSession->outputs();

        std::vector<RunOutput> outputs;
        outputs.reserve(tensors.size());
        for (std::size_t i = 0; i < tensors.size(); ++i) {
          core::Tensor& tensor = tensors[i];
          // The name the caller asked for, or the model's, in the same order
          // run() produced the tensors.
          const std::string name = outputNames.empty() || i >= outputNames.size()
                                       ? declared[i].name
                                       : outputNames[i];
          outputs.emplace_back(name, toJsDType(tensor.dtype()), toJsShape(tensor.shape()),
                               ArrayBuffer::copy(static_cast<const std::uint8_t*>(tensor.data()),
                                                 tensor.byteSize()));
        }
        return RunOnImageResult(std::move(outputs));
      });
}

}  // namespace margelo::nitro::onnx::integration
