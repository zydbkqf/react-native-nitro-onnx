#include "NitroOnnxIntegration.hpp"

#include <NitroModules/ArrayBuffer.hpp>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "nitro_onnx/core/native_api_version.hpp"
#include "nitro_onnx/integration/native_detect.hpp"
#include "nitro_onnx/integration/native_run_on_image.hpp"
#include "nitro_onnx/session/native_session.hpp"
#include "nitro_onnx/vision/native_bridge.hpp"
#include "nitro_onnx/vision/tensor_buffer.hpp"

#include "BindingConversions.hpp"

namespace margelo::nitro::onnx::vision {

namespace core = nitro_onnx::core;
namespace nv = nitro_onnx::vision;
namespace ns = nitro_onnx::session;

namespace {

std::runtime_error reject(std::string message) { return std::runtime_error(std::move(message)); }

// The three handles a frame needs, already checked and snapshotted where
// necessary. Borrowing them is JS-thread work: the worker lambda only ever sees
// plain C++ objects.
struct FrameHandles {
  std::shared_ptr<ns::NativeSession> session;
  std::shared_ptr<nv::NativePipeline> pipeline;
  std::shared_ptr<nv::NativeImage> image;
};

FrameHandles borrowFrame(const char* call,
                         const std::shared_ptr<margelo::nitro::onnx::vision::HybridSessionSpec>& session,
                         const std::shared_ptr<margelo::nitro::onnx::vision::HybridImagePipelineSpec>& pipeline,
                         const std::shared_ptr<margelo::nitro::onnx::vision::HybridImageSpec>& image) {
  const std::shared_ptr<ns::NativeSession> nativeSession = ns::nativeSession(session);
  if (nativeSession == nullptr) {
    throw reject(std::string(call) +
                 ": the session was not created by @react-native-nitro-onnx/session");
  }
  if (std::strcmp(nativeSession->apiVersion(), core::nativeApiVersion()) != 0) {
    throw reject(std::string(call) + ": session was built against native API " +
                 std::string(nativeSession->apiVersion()) + ", this package against " +
                 core::nativeApiVersion() + "; rebuild both");
  }

  const std::shared_ptr<nv::NativePipeline> nativePipeline = nv::nativePipeline(pipeline);
  if (nativePipeline == nullptr) {
    throw reject(std::string(call) +
                 ": the pipeline was not created by @react-native-nitro-onnx/vision");
  }
  if (!nativePipeline->usable()) {
    throw reject(std::string(call) + ": initialize the pipeline before the first frame");
  }

  std::shared_ptr<nv::NativeImage> nativeImage = nv::nativeImage(image);
  if (nativeImage == nullptr) {
    throw reject(std::string(call) +
                 ": the image was not created by @react-native-nitro-onnx/vision");
  }
  if (nativeImage->hosting() == nv::PixelHosting::Host) {
    nativeImage = snapshot(*nativeImage);
  }
  return FrameHandles{nativeSession, nativePipeline, nativeImage};
}

// JS hands us doubles; a threshold outside [0, 1] or NaN cannot mean anything.
double unitInterval(const std::optional<double>& value, double fallback, const char* name) {
  if (!value.has_value()) {
    return fallback;
  }
  if (!std::isfinite(*value) || *value < 0.0 || *value > 1.0) {
    throw std::invalid_argument(std::string(name) + " must be within [0, 1]");
  }
  return *value;
}

std::int32_t detectionCap(const std::optional<double>& value, std::int32_t fallback) {
  if (!value.has_value()) {
    return fallback;
  }
  if (!std::isfinite(*value) || *value < 0.0 ||
      *value > static_cast<double>(std::numeric_limits<std::int32_t>::max()) ||
      *value != std::trunc(*value)) {
    throw std::invalid_argument("maxDetections must be a non-negative integer");
  }
  return static_cast<std::int32_t>(*value);
}

}  // namespace

std::shared_ptr<Promise<RunOnImageResult>> NitroOnnxIntegration::run(
    const std::shared_ptr<margelo::nitro::onnx::vision::HybridSessionSpec>& session,
    const std::shared_ptr<margelo::nitro::onnx::vision::HybridImagePipelineSpec>& pipeline,
    const std::shared_ptr<margelo::nitro::onnx::vision::HybridImageSpec>& image,
    const std::string& inputName, const std::vector<std::string>& outputNames) {
  FrameHandles frame;
  try {
    // Everything that touches the arguments happens here, on the JS thread: the
    // handles are borrowed, and a Host image is snapshotted before the worker can
    // ever see it.
    frame = borrowFrame("run", session, pipeline, image);
  } catch (const std::exception&) {
    return Promise<RunOnImageResult>::rejected(std::current_exception());
  }

  const std::shared_ptr<ns::NativeSession> nativeSession = frame.session;
  const std::shared_ptr<nv::NativePipeline> nativePipeline = frame.pipeline;
  const std::shared_ptr<nv::NativeImage> nativeImage = frame.image;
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

std::shared_ptr<Promise<std::vector<Detection>>> NitroOnnxIntegration::detectYolo(
    const std::shared_ptr<margelo::nitro::onnx::vision::HybridSessionSpec>& session,
    const std::shared_ptr<margelo::nitro::onnx::vision::HybridImagePipelineSpec>& pipeline,
    const std::shared_ptr<margelo::nitro::onnx::vision::HybridImageSpec>& image,
    const IntegrationDetectOptions& options) {
  FrameHandles frame;
  // The native options hold a string_view over inputName/outputName, so the
  // strings have to outlive the worker: keep them here and capture them by value.
  std::string inputName;
  std::vector<std::string> outputNames;
  std::string outputName;
  nitro_onnx::models::DetectionOptions detection;
  bool endToEnd = false;
  try {
    frame = borrowFrame("detectYolo", session, pipeline, image);

    // Defaults mirror DetectionOptions: undefined means the decoder's own
    // default, and only a value it cannot use is rejected.
    inputName = options.inputName.value_or(std::string{});
    outputNames = options.outputNames.value_or(std::vector<std::string>{});
    outputName = options.outputName.value_or(std::string{});
    detection.scoreThreshold =
        static_cast<float>(unitInterval(options.scoreThreshold, 0.25, "scoreThreshold"));
    detection.iouThreshold =
        static_cast<float>(unitInterval(options.iouThreshold, 0.45, "iouThreshold"));
    detection.maxDetections = detectionCap(options.maxDetections, 300);
    endToEnd = options.endToEnd.value_or(false);
  } catch (const std::exception&) {
    return Promise<std::vector<Detection>>::rejected(std::current_exception());
  }

  const std::shared_ptr<ns::NativeSession> nativeSession = frame.session;
  const std::shared_ptr<nv::NativePipeline> nativePipeline = frame.pipeline;
  const std::shared_ptr<nv::NativeImage> nativeImage = frame.image;
  return Promise<std::vector<Detection>>::async(
      [nativeSession, nativePipeline, nativeImage, inputName, outputNames, outputName,
       detection, endToEnd]() {
        // Same per-call scratch rule as run(): two frames in flight must not
        // share a destination buffer.
        const nv::ImageOutputSpec& output = nativePipeline->output();
        nv::TensorBuffer scratch = nv::TensorBuffer::alloc(output.shape, output.dtype);

        nitro_onnx::integration::NativeDetectOptions nativeOptions;
        nativeOptions.run.inputName = inputName;
        nativeOptions.run.outputNames = outputNames;
        nativeOptions.outputName = outputName;
        nativeOptions.detection = detection;
        nativeOptions.detection.endToEnd = endToEnd;

        auto result = nitro_onnx::integration::runOnImageDetect(
            *nativePipeline, *nativeImage, scratch, *nativeSession, nativeOptions);
        if (const auto* error = std::get_if<core::NativeError>(&result)) {
          throw reject(error->message);
        }

        const std::vector<nitro_onnx::models::Detection>& decoded =
            std::get<std::vector<nitro_onnx::models::Detection>>(result);
        std::vector<Detection> detections;
        detections.reserve(decoded.size());
        for (const nitro_onnx::models::Detection& box : decoded) {
          detections.emplace_back(box.classId, std::string{}, box.score, box.box.x0, box.box.y0,
                                  box.box.x1, box.box.y1, std::nullopt, std::nullopt);
        }
        return detections;
      });
}

}  // namespace margelo::nitro::onnx::vision
