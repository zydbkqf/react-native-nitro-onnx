#include "SegmenterObject.hpp"

#include <NitroModules/ArrayBuffer.hpp>
#include <NitroModules/Promise.hpp>

#include "error_wire.hpp"
#include "EvidenceWire.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "VisionConversions.hpp"
#include "VisionDecode.hpp"
#include "VisionIo.hpp"
#include "nitro_onnx/session/serialized_session.hpp"
#include "nitro_onnx/session/native_session.hpp"
#include "SessionOptions.hpp"

#include "nitro_onnx/core/session.hpp"
#include "nitro_onnx/integration/native_detect.hpp"
#include "nitro_onnx/vision/preprocess.hpp"
#include "nitro_onnx/vision/tensor_buffer.hpp"

namespace margelo::nitro::onnx::vision {

namespace core = nitro_onnx::core;
namespace nv = nitro_onnx::vision;
namespace ns = nitro_onnx::session;
namespace ni = nitro_onnx::integration;
namespace models = nitro_onnx::models;

namespace {

nitro_onnx::vision::Error reject(std::string message) {
  return nitro_onnx::vision::Error(nitro_onnx::vision::Error::Code::InvalidArgument,
                                    std::move(message));
}

std::vector<std::uint8_t> readFile(const std::string& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    throw reject("cannot open model file: " + path);
  }
  input.seekg(0, std::ios::end);
  const std::streamoff size = input.tellg();
  if (size <= 0) {
    throw reject("model file is empty: " + path);
  }
  input.seekg(0, std::ios::beg);
  std::vector<std::uint8_t> bytes(static_cast<std::size_t>(size));
  if (!input.read(reinterpret_cast<char*>(bytes.data()), size)) {
    throw reject("cannot read model file: " + path);
  }
  return bytes;
}

double unitInterval(const std::optional<double>& value, double fallback, const char* name) {
  if (!value.has_value()) {
    return fallback;
  }
  if (!std::isfinite(*value) || *value < 0.0 || *value > 1.0) {
    throw std::invalid_argument(std::string(name) + " must be within [0, 1]");
  }
  return *value;
}

std::int32_t positiveInteger(const std::optional<double>& value, std::int32_t fallback,
                             const char* name) {
  if (!value.has_value()) {
    return fallback;
  }
  if (!std::isfinite(*value) || *value <= 0.0 ||
      *value > static_cast<double>(std::numeric_limits<std::int32_t>::max()) ||
      *value != std::trunc(*value)) {
    throw std::invalid_argument(std::string(name) + " must be a positive integer");
  }
  return static_cast<std::int32_t>(*value);
}

struct ModelShape {
  std::int32_t width = 640;
  std::int32_t height = 640;
  nv::TensorLayout layout = nv::TensorLayout::NCHW;
};

ModelShape inferShape(const core::TensorInfo& input, const std::optional<DetectorInput>& config) {
  if (input.shape.size() != 4) {
    throw reject("model input '" + input.name + "' is not a 4-D image tensor");
  }
  const auto channels = [](std::int64_t value) { return value >= 1 && value <= 4; };
  ModelShape shape;
  if (channels(input.shape[1])) {
    shape.layout = nv::TensorLayout::NCHW;
    shape.height = static_cast<std::int32_t>(input.shape[2]);
    shape.width = static_cast<std::int32_t>(input.shape[3]);
  } else if (channels(input.shape[3])) {
    shape.layout = nv::TensorLayout::NHWC;
    shape.height = static_cast<std::int32_t>(input.shape[1]);
    shape.width = static_cast<std::int32_t>(input.shape[2]);
  } else {
    throw reject("model input '" + input.name + "' has no identifiable channel axis");
  }
  const std::int64_t expectedWidth =
      shape.layout == nv::TensorLayout::NCHW ? input.shape[3] : input.shape[2];
  const std::int64_t expectedHeight =
      shape.layout == nv::TensorLayout::NCHW ? input.shape[2] : input.shape[1];
  if (config.has_value()) {
    if (config->width <= 0 || config->height <= 0) {
      throw reject("input size must be positive");
    }
    if ((expectedWidth >= 0 && config->width != expectedWidth) ||
        (expectedHeight >= 0 && config->height != expectedHeight)) {
      throw reject("input size disagrees with model input '" + input.name + "'");
    }
    shape.width = config->width;
    shape.height = config->height;
    if (config->layout.has_value()) {
      shape.layout = toNativeLayout(*config->layout);
    }
  } else {
    shape.width = expectedWidth >= 0 ? static_cast<std::int32_t>(expectedWidth) : 640;
    shape.height = expectedHeight >= 0 ? static_cast<std::int32_t>(expectedHeight) : 640;
  }
  return shape;
}

nv::PreprocessOptions toPreprocess(const DetectorInput& input, const ModelShape& shape) {
  nv::PreprocessOptions options;
  options.outputWidth = shape.width;
  options.outputHeight = shape.height;
  options.layout = shape.layout;
  options.outputFormat =
      input.format.has_value() ? toNativePixelFormat(*input.format) : nv::PixelFormat::RGB888;
  options.resizeMode = nv::ResizeMode::Fit;
  options.padValue = 114;
  if (input.resizeMode.has_value()) {
    options.resizeMode = toNativeResizeMode(*input.resizeMode);
  }
  if (input.interpolation.has_value()) {
    options.interpolation = toNativeInterpolation(*input.interpolation);
  }
  if (input.crop.has_value()) {
    const CropBox& crop = *input.crop;
    options.crop = nv::BoxF{.x0 = static_cast<float>(crop.x),
                            .y0 = static_cast<float>(crop.y),
                            .x1 = static_cast<float>(crop.x + crop.width),
                            .y1 = static_cast<float>(crop.y + crop.height)};
  }
  if (input.colorMatrix.has_value()) {
    const ColorMatrix& matrix = *input.colorMatrix;
    nv::YuvMatrix native;
    native.space = matrix.space == ColorSpace::BT709 ? nv::ColorSpace::BT709 : nv::ColorSpace::BT601;
    native.range = matrix.range == ColorRange::FULL ? nv::ColorRange::Full
                                                    : nv::ColorRange::Limited;
    options.colorMatrix = native;
  }
  if (input.alphaAssociation.has_value()) {
    options.alphaAssociation = toNativeAlphaAssociation(*input.alphaAssociation);
  }
  if (input.alphaMode.has_value()) {
    options.alphaMode = toNativeAlphaMode(*input.alphaMode);
  }
  options.normalize.scale = 1.0f / 255.0f;
  if (input.normalize.has_value()) {
    const NormalizeConfig& normalize = *input.normalize;
    if (normalize.scale.has_value()) {
      options.normalize.scale = static_cast<float>(*normalize.scale);
    }
    if (normalize.meanNormalized.has_value()) {
      options.normalize.meanNormalized.assign(normalize.meanNormalized->begin(),
                                              normalize.meanNormalized->end());
    }
    if (normalize.stdNormalized.has_value()) {
      options.normalize.stdNormalized.assign(normalize.stdNormalized->begin(),
                                             normalize.stdNormalized->end());
    }
  }
  return options;
}

}  // namespace

SegmenterObject::SegmenterObject() : HybridObject(TAG) {}

DetectorState SegmenterObject::getState() {
  std::lock_guard<std::mutex> guard(state_->mutex);
  return state_->state;
}

std::shared_ptr<Promise<void>> SegmenterObject::loadFromFile(
    const std::string& path, const std::optional<SegmenterConfig>& config) {
  if (path.empty()) {
    return wire::rejectedNormalized<void>(
        std::make_exception_ptr(std::invalid_argument("loadFromFile: path is empty")));
  }
  return load({}, path, config);
}

std::shared_ptr<Promise<void>> SegmenterObject::loadFromBytes(
    const std::shared_ptr<ArrayBuffer>& bytes, const std::optional<SegmenterConfig>& config) {
  if (bytes == nullptr || bytes->size() == 0) {
    return wire::rejectedNormalized<void>(
        std::make_exception_ptr(std::invalid_argument("loadFromBytes: bytes are empty")));
  }
  std::vector<std::uint8_t> staged(bytes->size());
  std::memcpy(staged.data(), bytes->data(), staged.size());
  return load(std::move(staged), {}, config);
}

void SegmenterObject::unload() {
  std::lock_guard<std::mutex> guard(state_->mutex);
  ++state_->generation;
  state_->loaded.reset();
  state_->state = DetectorState::IDLE;
}

std::vector<ExecutionEvidence> SegmenterObject::executionEvidence() {
  std::lock_guard<std::mutex> guard(state_->mutex);
  if (state_->state != DetectorState::READY || state_->loaded == nullptr ||
      !state_->loaded->session) {
    return {};
  }
  auto& session = state_->loaded->session;
  session->finishProfiling();
  return toSpecEvidence(session->executionEvidence());
}

std::shared_ptr<Promise<void>> SegmenterObject::load(std::vector<std::uint8_t> bytes,
                                                     std::string path,
                                                     const std::optional<SegmenterConfig>& config) {
  SegmenterConfig effective = config.value_or(SegmenterConfig{});
  const core::SessionOptions sessionOptions =
      toCoreOptions(effective.session, effective.provider);

  const std::string inputName = effective.inputName.value_or(std::string{});
  const std::string predictionName = effective.outputName.value_or(std::string{});
  const std::string prototypeName = effective.protoOutputName.value_or(std::string{});
  const Params params{
      static_cast<float>(unitInterval(effective.scoreThreshold, 0.25, "scoreThreshold")),
      static_cast<float>(unitInterval(effective.iouThreshold, 0.45, "iouThreshold")),
      static_cast<float>(unitInterval(effective.maskThreshold, 0.5, "maskThreshold")),
      positiveInteger(effective.maxDetections, 100, "maxDetections"),
      positiveInteger(effective.maxMaskExtent, 512, "maxMaskExtent"),
  };
  const std::optional<DetectorInput> input = effective.input;
  const std::vector<std::string> labels = effective.labels.value_or(std::vector<std::string>{});

  std::uint64_t generation = 0;
  {
    std::lock_guard<std::mutex> guard(state_->mutex);
    generation = ++state_->generation;
    if (state_->loaded == nullptr) {
      state_->state = DetectorState::LOADING;
    }
  }

  return wire::asyncWireVoid(
      [bytes = std::move(bytes), path = std::move(path), sessionOptions, inputName,
       predictionName, prototypeName, input, labels, params, generation, state = state_]() {
        try {
          std::shared_ptr<core::Session> session;
          if (!bytes.empty()) {
            session = std::make_shared<core::Session>(bytes.data(), bytes.size(), sessionOptions);
          } else {
            std::vector<std::uint8_t> model = readFile(path);
            session = std::make_shared<core::Session>(model.data(), model.size(), sessionOptions);
          }
          auto loaded = std::make_shared<Loaded>();
          loaded->session = ns::serializedSession(ns::coreBackedSession(std::move(session)));
          loaded->labels = labels;
          loaded->params = params;

          const std::vector<core::TensorInfo>& inputs = loaded->session->inputs();
          if (inputs.empty()) {
            throw reject("model declares no input");
          }
          const core::TensorInfo* declared = nullptr;
          for (const core::TensorInfo& info : inputs) {
            if (inputName.empty() || info.name == inputName) {
              declared = &info;
              break;
            }
          }
          if (declared == nullptr) {
            throw reject("model has no input named '" + inputName + "'");
          }
          if (declared->dtype != core::DType::Float32) {
            throw reject("model input is not float32");
          }
          loaded->inputName = declared->name;
          const ModelShape shape = inferShape(*declared, input);
          loaded->preprocess = toPreprocess(input.value_or(DetectorInput{}), shape);

          const std::vector<core::TensorInfo>& outputs = loaded->session->outputs();
          if (outputs.size() < 2) {
            throw reject("YOLO-seg model needs prediction and prototype outputs");
          }
          loaded->predictionName = predictionName.empty() ? outputs[0].name : predictionName;
          loaded->prototypeName = prototypeName.empty() ? outputs[1].name : prototypeName;

          {
            std::lock_guard<std::mutex> guard(state->mutex);
            if (generation != state->generation) {
              throw reject("load superseded by a newer request");
            }
            state->loaded = std::move(loaded);
            state->state = DetectorState::READY;
          }
        } catch (...) {
          std::lock_guard<std::mutex> guard(state->mutex);
          if (generation == state->generation) {
            // A failed reload keeps the model that was already serving; only a
            // failure with nothing loaded reports FAILED.
            state->state =
                state->loaded != nullptr ? DetectorState::READY : DetectorState::FAILED;
          }
          throw;
        }
      });
}

SegmenterObject::Params SegmenterObject::resolveParams(
    const Loaded& loaded, const std::optional<SegmentOptions>& options) {
  const SegmentOptions effective = options.value_or(SegmentOptions{});
  Params params = loaded.params;
  params.scoreThreshold =
      static_cast<float>(unitInterval(effective.scoreThreshold, params.scoreThreshold,
                                      "scoreThreshold"));
  params.iouThreshold = static_cast<float>(
      unitInterval(effective.iouThreshold, params.iouThreshold, "iouThreshold"));
  params.maskThreshold = static_cast<float>(
      unitInterval(effective.maskThreshold, params.maskThreshold, "maskThreshold"));
  params.maxDetections = positiveInteger(effective.maxDetections, params.maxDetections,
                                         "maxDetections");
  params.maxMaskExtent = positiveInteger(effective.maxMaskExtent, params.maxMaskExtent,
                                         "maxMaskExtent");
  return params;
}

std::vector<models::Segmentation> SegmenterObject::runSegmentModels(
    const std::shared_ptr<Loaded>& loaded, const std::shared_ptr<nv::NativeImage>& image,
    const Params& params) {
  std::shared_ptr<nv::NativePipeline> pipeline;
  {
    std::lock_guard<std::mutex> guard(loaded->compileMutex);
    const nv::ImageView& view = image->view();
    if (!loaded->plan.valid() || !loaded->sourceKnown || loaded->sourceWidth != view.width ||
        loaded->sourceHeight != view.height || loaded->sourceFormat != view.format) {
      loaded->plan = nv::PreprocessPlan::compile(view, loaded->preprocess);
      loaded->pipeline = nv::nativePipeline(loaded->plan);
      loaded->sourceKnown = true;
      loaded->sourceWidth = view.width;
      loaded->sourceHeight = view.height;
      loaded->sourceFormat = view.format;
    }
    pipeline = loaded->pipeline;
  }

  const nv::ImageOutputSpec& output = pipeline->output();
  nv::TensorBuffer scratch = nv::TensorBuffer::alloc(output.shape, output.dtype);

  ni::NativeSegmentOptions native;
  native.run.inputName = loaded->inputName;
  native.run.outputNames = {loaded->predictionName, loaded->prototypeName};
  native.segmentation.scoreThreshold = params.scoreThreshold;
  native.segmentation.iouThreshold = params.iouThreshold;
  native.segmentation.maskThreshold = params.maskThreshold;
  native.segmentation.maxDetections = params.maxDetections;
  native.segmentation.maxMaskExtent = params.maxMaskExtent;

  auto result = ni::runOnImageSegment(*pipeline, *image, scratch, *loaded->session, native);
  if (const core::NativeError* error = std::get_if<core::NativeError>(&result)) {
    throw reject(error->message);
  }
  // The native vector is what the stage wants; converting to the JS struct is
  // the wrapper's job, done once in runSegment below.
  return std::get<std::vector<models::Segmentation>>(result);
}

std::vector<Segmentation> SegmenterObject::runSegment(const std::shared_ptr<Loaded>& loaded,
                                                      const std::shared_ptr<nv::NativeImage>& image,
                                                      const Params& params) {
  const std::vector<models::Segmentation> decoded = runSegmentModels(loaded, image, params);
  std::vector<Segmentation> segmentations;
  segmentations.reserve(decoded.size());
  for (const models::Segmentation& item : decoded) {
    const std::size_t classIndex = static_cast<std::size_t>(item.classId);
    const std::string label = classIndex < loaded->labels.size() ? loaded->labels[classIndex] : "";
    // Cropped masks are box-local; callers overlay them at (x0, y0).
    segmentations.emplace_back(
        static_cast<double>(item.classId), label, static_cast<double>(item.score),
        static_cast<double>(item.box.x0), static_cast<double>(item.box.y0),
        static_cast<double>(item.box.x1), static_cast<double>(item.box.y1),
        static_cast<double>(item.width), static_cast<double>(item.height),
        ArrayBuffer::copy(item.mask));
  }
  return segmentations;
}

std::shared_ptr<Promise<std::vector<Segmentation>>> SegmenterObject::segmentImage(
    const std::shared_ptr<HybridImageSpec>& image,
    const std::optional<SegmentOptions>& options) {
  if (image == nullptr) {
    return wire::rejectedNormalized<std::vector<Segmentation>>(
        std::make_exception_ptr(std::invalid_argument("segmentImage: image is null")));
  }
  const auto concrete = std::dynamic_pointer_cast<ImageObject>(image);
  if (concrete == nullptr) {
    return wire::rejectedNormalized<std::vector<Segmentation>>(std::make_exception_ptr(
        reject("segmentImage: image was not created by this module")));
  }
  std::shared_ptr<Loaded> loaded;
  {
    std::lock_guard<std::mutex> guard(state_->mutex);
    if (state_->state != DetectorState::READY || state_->loaded == nullptr) {
      return wire::rejectedNormalized<std::vector<Segmentation>>(std::make_exception_ptr(
          reject("segmenter is not ready; call loadFromFile/loadFromBytes first")));
    }
    loaded = state_->loaded;
  }
  const Params params = resolveParams(*loaded, options);
  return wire::asyncWire<std::vector<Segmentation>>(
      [loaded, concrete, params]() { return runSegment(loaded, concrete->nativeImage(), params); });
}

std::shared_ptr<Promise<std::vector<Segmentation>>> SegmenterObject::segmentFromFile(
    const std::string& path, const std::optional<SegmentOptions>& options) {
  if (path.empty()) {
    return wire::rejectedNormalized<std::vector<Segmentation>>(
        std::make_exception_ptr(std::invalid_argument("segmentFromFile: path is empty")));
  }
  return segment({}, path, options);
}

std::shared_ptr<Promise<std::vector<Segmentation>>> SegmenterObject::segmentFromBytes(
    const std::shared_ptr<ArrayBuffer>& bytes,
    const std::optional<SegmentOptions>& options) {
  if (bytes == nullptr || bytes->size() == 0) {
    return wire::rejectedNormalized<std::vector<Segmentation>>(
        std::make_exception_ptr(std::invalid_argument("segmentFromBytes: bytes are empty")));
  }
  std::vector<std::uint8_t> staged(bytes->size());
  std::memcpy(staged.data(), bytes->data(), staged.size());
  return segment(std::move(staged), {}, options);
}

std::shared_ptr<Promise<std::vector<Segmentation>>> SegmenterObject::segment(
    std::vector<std::uint8_t> bytes, std::string path,
    const std::optional<SegmentOptions>& options) {
  std::shared_ptr<Loaded> loaded;
  {
    std::lock_guard<std::mutex> guard(state_->mutex);
    if (state_->state != DetectorState::READY || state_->loaded == nullptr) {
      return wire::rejectedNormalized<std::vector<Segmentation>>(std::make_exception_ptr(
          reject("segmenter is not ready; call loadFromFile/loadFromBytes first")));
    }
    loaded = state_->loaded;
  }
  const Params params = resolveParams(*loaded, options);
  return wire::asyncWire<std::vector<Segmentation>>(
      [loaded, bytes = std::move(bytes), path = std::move(path), params]() {
        std::vector<std::uint8_t> decoded =
            bytes.empty() ? readFileBytes(path) : std::vector<std::uint8_t>(bytes);
        auto image = imageFromBytes(decoded);
        return runSegment(loaded, image->nativeImage(), params);
      });
}

SegmenterObject::StageBackend::StageBackend(std::shared_ptr<Loaded> loaded)
    : loaded_(std::move(loaded)) {}

core::NativeResult<std::vector<models::Segmentation>> SegmenterObject::StageBackend::segment(
    const std::shared_ptr<nv::NativeImage>& image) {
  if (loaded_ == nullptr) {
    return core::NativeError{core::Error::Code::InvalidArgument,
                             "segmenter stage: segmenter is not ready"};
  }
  if (image == nullptr) {
    return core::NativeError{core::Error::Code::InvalidArgument, "segmenter stage: image is null"};
  }

  const std::shared_ptr<Loaded> loaded = loaded_;

  // Defaults captured at load, same rule as the detector stage: per-call options
  // are JS decisions, and the context is for frame values, not knobs.
  const Params params = SegmenterObject::resolveParams(*loaded, std::nullopt);
  try {
    return SegmenterObject::runSegmentModels(loaded, image, params);
  } catch (const std::exception& error) {
    // A throw here would cross into the camera's frame loop, which has no JS
    // frame to reject.
    return core::NativeError{core::Error::Code::InternalError, error.what()};
  }
}

double SegmenterObject::getStageHandle() {
  std::shared_ptr<Loaded> loaded;
  {
    std::lock_guard<std::mutex> guard(state_->mutex);
    if (state_->state == DetectorState::READY && state_->loaded != nullptr) {
      loaded = state_->loaded;
    }
  }
  if (loaded == nullptr) {
    return 0.0;
  }

  std::lock_guard<std::mutex> guard(stageMutex);
  if (stageHandle_ == 0 || stageLoaded_ != loaded) {
    stage = std::make_shared<ni::SegmenterStage>(std::make_shared<StageBackend>(loaded));
    stageLoaded_ = std::move(loaded);
    stageHandle_ = nv::stageHandleOf(stage);
  }
  return static_cast<double>(stageHandle_);
}

}  // namespace margelo::nitro::onnx::vision
