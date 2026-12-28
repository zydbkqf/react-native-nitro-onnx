#include "DetectorObject.hpp"

#include "QuadObject.hpp"

#include <NitroModules/ArrayBuffer.hpp>
#include <NitroModules/Promise.hpp>

#include "error_wire.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <exception>
#include <fstream>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "ImageObject.hpp"
#include "EvidenceWire.hpp"
#include "VisionConversions.hpp"
#include "VisionDecode.hpp"
#include "VisionIo.hpp"
#include "nitro_onnx/session/serialized_session.hpp"
#include "nitro_onnx/session/native_session.hpp"
#include "SessionOptions.hpp"

#include "nitro_onnx/core/session.hpp"
#include "nitro_onnx/core/tensor.hpp"
#include "nitro_onnx/integration/native_detect.hpp"
#include "nitro_onnx/vision/error.hpp"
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
  if (!std::isfinite(*value) || *value <= 0.0 ||
      *value > static_cast<double>(std::numeric_limits<std::int32_t>::max()) ||
      *value != std::trunc(*value)) {
    throw std::invalid_argument("maxDetections must be a positive integer");
  }
  return static_cast<std::int32_t>(*value);
}

// JS hands over class ids as doubles. A fractional or negative id cannot name a
// class, so it is rejected rather than silently matching nothing.
std::vector<std::int32_t> classFilter(const std::optional<std::vector<double>>& value) {
  std::vector<std::int32_t> classes;
  if (!value.has_value()) {
    return classes;
  }
  classes.reserve(value->size());
  for (const double id : *value) {
    if (!std::isfinite(id) || id < 0.0 || id != std::trunc(id) ||
        id > static_cast<double>(std::numeric_limits<std::int32_t>::max())) {
      throw std::invalid_argument("classes must hold non-negative integer ids");
    }
    classes.push_back(static_cast<std::int32_t>(id));
  }
  // Sorted once here so the per-box test is a binary search.
  std::sort(classes.begin(), classes.end());
  classes.erase(std::unique(classes.begin(), classes.end()), classes.end());
  return classes;
}

// The model owns the tensor geometry; a detector only needs to know how to fill
// it. NCHW with 1..4 channels and NHWC with 1..4 channels cover every vision
// model that exists, and anything else is rejected instead of guessed.
struct TensorShape {
  std::int32_t width = 0;
  std::int32_t height = 0;
  nv::TensorLayout layout = nv::TensorLayout::NCHW;
};

TensorShape inferShape(const core::TensorInfo& input, const std::optional<DetectorInput>& config,
                       DetectorType type) {
  if (input.shape.size() != 4) {
    throw reject("model input '" + input.name + "' is not a 4-D image tensor");
  }

  TensorShape shape;
  const auto channels = [](std::int64_t value) { return value >= 1 && value <= 4; };
  if (channels(input.shape[1])) {
    shape.layout = nv::TensorLayout::NCHW;
    shape.height = static_cast<std::int32_t>(input.shape[2]);
    shape.width = static_cast<std::int32_t>(input.shape[3]);
  } else if (channels(input.shape[3])) {
    shape.layout = nv::TensorLayout::NHWC;
    shape.height = static_cast<std::int32_t>(input.shape[1]);
    shape.width = static_cast<std::int32_t>(input.shape[2]);
  } else {
    throw reject("model input '" + input.name +
                 "' has no channel axis a detector can identify");
  }

  if (config.has_value() && config->layout.has_value()) {
    shape.layout = toNativeLayout(*config->layout);
    const std::int64_t channelAxis = shape.layout == nv::TensorLayout::NCHW
                                         ? input.shape[1]
                                         : input.shape[3];
    if (!channels(channelAxis)) {
      throw reject("input layout disagrees with model input '" + input.name + "'");
    }
  }

  // Axes are judged separately: a model may fix height and leave width dynamic
  // (or the reverse), and a dynamic batch must not make the spatial extents look
  // dynamic too. A negative dimension is ONNX's "unknown" marker.
  const std::int64_t expectedWidth = shape.layout == nv::TensorLayout::NCHW
                                         ? input.shape[3]
                                         : input.shape[2];
  const std::int64_t expectedHeight = shape.layout == nv::TensorLayout::NCHW
                                          ? input.shape[2]
                                          : input.shape[1];
  const bool widthFixed = expectedWidth >= 0;
  const bool heightFixed = expectedHeight >= 0;

  if (config.has_value()) {
    const std::int32_t width = toExtent(config->width, "input.width");
    const std::int32_t height = toExtent(config->height, "input.height");
    if ((heightFixed && height != expectedHeight) || (widthFixed && width != expectedWidth)) {
      // An override that disagrees with a fixed axis is a caller bug, and ONNX
      // Runtime would only say "got 640 expected 512" much later.
      throw reject("input size " + std::to_string(width) + "x" + std::to_string(height) +
                   " disagrees with model input '" + input.name + "'");
    }
    shape.width = width;
    shape.height = height;
  } else {
    // 640 is the size Ultralytics trains and exports at, while PP-OCRv5's
    // detector is exported fully dynamic and commonly runs at 960. Only the
    // dynamic axes fall back, so a fixed extent stays as declared.
    std::int32_t fallback = 640;
    switch (type) {
      case DetectorType::PADDLE_DB:
        fallback = 960;
        break;
      case DetectorType::DOCUMENT_QUAD:
      case DetectorType::DOCUMENT_MASK:
        fallback = 512;
        break;
      case DetectorType::BLAZEFACE:
        fallback = 128;
        break;
      case DetectorType::MOVENET:
        fallback = 192;
        break;
      case DetectorType::YOLO:
        break;
    }
    shape.width = widthFixed ? static_cast<std::int32_t>(expectedWidth) : fallback;
    shape.height = heightFixed ? static_cast<std::int32_t>(expectedHeight) : fallback;
  }

  if (shape.width <= 0 || shape.height <= 0) {
    throw reject("model input '" + input.name + "' has no usable spatial extent");
  }
  return shape;
}

nv::PreprocessOptions toPreprocess(const DetectorInput& input, const TensorShape& shape,
                                   DetectorType type) {
  nv::PreprocessOptions options;
  options.outputWidth = shape.width;
  options.outputHeight = shape.height;
  options.layout = shape.layout;
  options.outputFormat =
      input.format.has_value() ? toNativePixelFormat(*input.format) : nv::PixelFormat::RGB888;
  // Box detectors are letterboxed: a stretched frame changes the aspect ratio
  // every box is expressed in. Document and pose types override this below.
  options.resizeMode = nv::ResizeMode::Fit;
  options.padValue = type == DetectorType::YOLO ? 114 : 0;
  if (type == DetectorType::DOCUMENT_QUAD || type == DetectorType::DOCUMENT_MASK) {
    // Direct quad and mask models regress against the whole frame, not a
    // letterbox or a centre crop; stretching keeps their corners source-relative.
    options.resizeMode = nv::ResizeMode::Stretch;
  }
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
  if (type == DetectorType::PADDLE_DB) {
    // PaddleOCR detection: ImageNet mean/std after x/255.
    options.normalize.meanNormalized = {0.485f, 0.456f, 0.406f};
    options.normalize.stdNormalized = {0.229f, 0.224f, 0.225f};
  } else if (type == DetectorType::BLAZEFACE) {
    // MediaPipe BlazeFace expects [-1, 1]: 2 * x / 255 - 1.
    options.normalize.scale = 2.0f / 255.0f;
    options.normalize.meanNormalized = {1.0f, 1.0f, 1.0f};
    options.normalize.stdNormalized = {1.0f, 1.0f, 1.0f};
  } else if (type == DetectorType::MOVENET) {
    // MoveNet takes raw 0..255 pixels; its ONNX exports may cast to int32 internally.
    options.normalize.scale = 1.0f;
    options.resizeMode = nv::ResizeMode::Fill;
  }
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
  if (input.padValue.has_value()) {
    if (!std::isfinite(*input.padValue) || *input.padValue < 0.0 ||
        *input.padValue > 255.0 || *input.padValue != std::trunc(*input.padValue)) {
      throw std::invalid_argument("padValue must be an integer within [0, 255]");
    }
    options.padValue = static_cast<std::int32_t>(*input.padValue);
  }
  return options;
}

}  // namespace

DetectorObject::DetectorObject() : HybridObject(TAG) {}

DetectorState DetectorObject::getState() {
  const auto state = state_;
  std::lock_guard<std::mutex> guard(state->mutex);
  return state->state;
}

std::vector<std::string> DetectorObject::getLabels() {
  const auto state = state_;
  std::lock_guard<std::mutex> guard(state->mutex);
  return state->loaded == nullptr ? std::vector<std::string>{} : state->loaded->labels;
}

void DetectorObject::unload() {
  const auto state = state_;
  std::lock_guard<std::mutex> guard(state->mutex);
  ++state->generation;
  state->loaded.reset();
  state->state = DetectorState::IDLE;
}

std::vector<ExecutionEvidence> DetectorObject::executionEvidence() {
  const auto state = state_;
  std::lock_guard<std::mutex> guard(state->mutex);
  if (state->state != DetectorState::READY || state->loaded == nullptr ||
      !state->loaded->session) {
    return {};
  }
  auto& session = state->loaded->session;
  session->finishProfiling();
  return toSpecEvidence(session->executionEvidence());
}

std::shared_ptr<Promise<void>> DetectorObject::loadFromFile(
    const std::string& path, const std::optional<DetectorConfig>& config) {
  if (path.empty()) {
    return wire::rejectedNormalized<void>(
        std::make_exception_ptr(std::invalid_argument("loadFromFile: path is empty")));
  }
  return load({}, path, config);
}

std::shared_ptr<Promise<void>> DetectorObject::loadFromBytes(
    const std::shared_ptr<ArrayBuffer>& bytes, const std::optional<DetectorConfig>& config) {
  if (bytes == nullptr || bytes->size() == 0) {
    return wire::rejectedNormalized<void>(
        std::make_exception_ptr(std::invalid_argument("loadFromBytes: bytes are empty")));
  }
  // Read JS-owned memory here, on the thread allowed to touch it. ONNX Runtime
  // only needs the bytes during construction, so the copy can die with load.
  std::vector<std::uint8_t> staged(bytes->size());
  std::memcpy(staged.data(), bytes->data(), staged.size());
  return load(std::move(staged), {}, config);
}

std::shared_ptr<Promise<void>> DetectorObject::load(std::vector<std::uint8_t> bytes,
                                                    std::string path,
                                                    const std::optional<DetectorConfig>& config) {
  // Every argument check happens before the worker is occupied: a bad config
  // rejects instead of loading a 10 MB model first.
  if (!config.has_value()) {
    return wire::rejectedNormalized<void>(std::make_exception_ptr(
        reject("DetectorConfig.type is required")));
  }
  core::SessionOptions sessionOptions = toCoreOptions(config->session, config->provider);
  DetectorConfig effective = *config;
  const DetectorType type = effective.type;
  const float defaultScoreThreshold =
      type == DetectorType::PADDLE_DB ? 0.3f
      : type == DetectorType::BLAZEFACE ? 0.5f
      : type == DetectorType::DOCUMENT_QUAD || type == DetectorType::DOCUMENT_MASK ? 0.9f
                                                                                    : 0.25f;
  const std::string inputName = effective.inputName.value_or(std::string{});
  const std::string outputName = effective.outputName.value_or(std::string{});
  const float scoreThreshold =
      static_cast<float>(unitInterval(effective.scoreThreshold, defaultScoreThreshold,
                                     "scoreThreshold"));
  const float iouThreshold =
      static_cast<float>(unitInterval(effective.iouThreshold, 0.45, "iouThreshold"));
  const std::int32_t maxDetections = detectionCap(effective.maxDetections, 300);
  const bool endToEnd = effective.endToEnd.value_or(false);
  const std::vector<std::int32_t> classes = classFilter(effective.classes);
  nitro_onnx::models::DocumentMaskOptions maskOptions;
  if (effective.documentMask.has_value()) {
    const DocumentMaskConfig& mask = *effective.documentMask;
    maskOptions.threshold = static_cast<float>(
        unitInterval(mask.threshold, 0.5, "documentMask.threshold"));
    switch (mask.activation.value_or(DocumentMaskActivation::AUTO)) {
      case DocumentMaskActivation::NONE:
        maskOptions.activation = nitro_onnx::models::DocumentMaskActivation::None;
        break;
      case DocumentMaskActivation::SIGMOID:
        maskOptions.activation = nitro_onnx::models::DocumentMaskActivation::Sigmoid;
        break;
      default:
        maskOptions.activation = nitro_onnx::models::DocumentMaskActivation::Auto;
        break;
    }
    maskOptions.region = mask.region.value_or(DocumentMaskRegion::ALL) == DocumentMaskRegion::LARGEST
                             ? nitro_onnx::models::DocumentMaskRegion::Largest
                             : nitro_onnx::models::DocumentMaskRegion::All;
  }
  models::BlazeFaceScoreActivation blazeActivation = models::BlazeFaceScoreActivation::Sigmoid;
  if (effective.blazeface.has_value()) {
    const BlazeFaceConfig& blaze = *effective.blazeface;
    switch (blaze.activation.value_or(BlazeFaceScoreActivation::SIGMOID)) {
      case BlazeFaceScoreActivation::SIGMOID:
        blazeActivation = models::BlazeFaceScoreActivation::Sigmoid;
        break;
      case BlazeFaceScoreActivation::IDENTITY:
        blazeActivation = models::BlazeFaceScoreActivation::Identity;
        break;
      default:
        blazeActivation = models::BlazeFaceScoreActivation::Auto;
        break;
    }
  }

  const auto state = state_;
  std::uint64_t generation = 0;
  {
    std::lock_guard<std::mutex> guard(state->mutex);
    generation = ++state->generation;
    // A reload must not make the current model unavailable: only a first load
    // (or a load after failure) has nothing to serve and reports LOADING.
    if (state->loaded == nullptr) {
      state->state = DetectorState::LOADING;
    }
  }

  return wire::asyncWireVoid([bytes = std::move(bytes), path = std::move(path),
                               sessionOptions = std::move(sessionOptions), effective, inputName,
                               outputName, scoreThreshold, iouThreshold, maxDetections,
                               type, endToEnd, maskOptions, blazeActivation, classes,
                               generation, state]() {
    try {
      std::shared_ptr<core::Session> session;
      if (!bytes.empty()) {
        session = std::make_shared<core::Session>(bytes.data(), bytes.size(), sessionOptions);
      } else {
        std::vector<std::uint8_t> model = readFile(path);
        session = std::make_shared<core::Session>(model.data(), model.size(), sessionOptions);
      }

      auto loaded = std::make_shared<Loaded>();
      loaded->type = type;
      loaded->session = ns::serializedSession(ns::coreBackedSession(std::move(session)));
      loaded->outputName = outputName;
      loaded->auxOutputName = effective.auxOutputName.value_or(std::string{});
      if (type == DetectorType::BLAZEFACE) {
        const std::vector<core::TensorInfo>& outputs = loaded->session->outputs();
        if (outputs.size() < 2) {
          throw reject("blazeface model needs regressor and classificator outputs");
        }
        if (loaded->outputName.empty()) {
          loaded->outputName = outputs[0].name;
        }
        if (loaded->auxOutputName.empty()) {
          loaded->auxOutputName = outputs[1].name;
        }
      }
      loaded->labels = effective.labels.value_or(std::vector<std::string>{});
      if (loaded->labels.empty()) {
        if (type == DetectorType::BLAZEFACE) {
          loaded->labels = {"face"};
        } else if (type == DetectorType::MOVENET) {
          loaded->labels = {"person"};
        } else if (type == DetectorType::DOCUMENT_QUAD || type == DetectorType::DOCUMENT_MASK) {
          loaded->labels = {"document"};
        }
      }
      loaded->inputName = inputName;
      loaded->normalizedCoordinates =
          !effective.coordinates.has_value() || *effective.coordinates == CoordinateSpace::NORMALIZED;
      loaded->documentMask = maskOptions;
      loaded->blazefaceActivation = blazeActivation;
      loaded->scoreThreshold = scoreThreshold;
      loaded->iouThreshold = iouThreshold;
      loaded->maxDetections = maxDetections;
      loaded->endToEnd = endToEnd;
      loaded->classes = classes;

      // The shape comes from the session, not from the caller: a detector that
      // fills a tensor the model does not declare is a bug caught here.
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
      if (declared->dtype != core::DType::Float32 && declared->dtype != core::DType::UInt8 &&
          declared->dtype != core::DType::Int32) {
        throw reject("model input '" + declared->name +
                     "' must be float32, uint8 or int32; image tensors are converted after the "
                     "preprocess pass");
      }
      const TensorShape shape = inferShape(*declared, effective.input, type);
      loaded->preprocess =
          toPreprocess(effective.input.value_or(DetectorInput{}), shape, type);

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
        // A failed reload leaves the model that was already serving in place;
        // only a failure with nothing loaded reports FAILED.
        state->state = state->loaded != nullptr ? DetectorState::READY : DetectorState::FAILED;
      }
      throw;
    }
  });
}

std::shared_ptr<Promise<std::vector<Detection>>> DetectorObject::detectFromFile(
    const std::string& path, const std::optional<DetectOptions>& options) {
  if (path.empty()) {
    return wire::rejectedNormalized<std::vector<Detection>>(
        std::make_exception_ptr(std::invalid_argument("detectFromFile: path is empty")));
  }
  return detect({}, path, options);
}

std::shared_ptr<Promise<std::vector<Detection>>> DetectorObject::detectFromBytes(
    const std::shared_ptr<ArrayBuffer>& bytes, const std::optional<DetectOptions>& options) {
  if (bytes == nullptr || bytes->size() == 0) {
    return wire::rejectedNormalized<std::vector<Detection>>(
        std::make_exception_ptr(std::invalid_argument("detectFromBytes: bytes are empty")));
  }
  std::vector<std::uint8_t> staged(bytes->size());
  std::memcpy(staged.data(), bytes->data(), staged.size());
  return detect(std::move(staged), {}, options);
}

DetectorObject::DetectParams DetectorObject::resolveParams(
    const Loaded& loaded, const std::optional<DetectOptions>& options) {
  // Per-call options are merged over the defaults captured at load. Validation
  // is still JS-thread work.
  const DetectOptions effective = options.value_or(DetectOptions{});
  DetectParams params;
  params.scoreThreshold = static_cast<float>(
      unitInterval(effective.scoreThreshold, loaded.scoreThreshold, "scoreThreshold"));
  params.iouThreshold = static_cast<float>(
      unitInterval(effective.iouThreshold, loaded.iouThreshold, "iouThreshold"));
  params.maxDetections = detectionCap(effective.maxDetections, loaded.maxDetections);
  params.outputName = effective.outputName.value_or(loaded.outputName);
  params.endToEnd = effective.endToEnd.value_or(loaded.endToEnd);
  // An explicit `classes` replaces the load default entirely; empty means the
  // caller wants every class, not that it wants none.
  params.classes = effective.classes.has_value() ? classFilter(effective.classes) : loaded.classes;
  params.paddleDb = loaded.type == DetectorType::PADDLE_DB;
  return params;
}

// The decoder's own result, before it is wrapped for JS. A pipeline stage needs
// the boxes, not the hybrid objects, so both paths share this one decode.
core::NativeResult<std::vector<models::Detection>> DetectorObject::decodeDetections(
    const std::shared_ptr<Loaded>& loaded,
    const std::shared_ptr<nv::NativeImage>& image, const DetectParams& params,
    const std::optional<nv::YuvMatrix>& matrixOverride, std::int32_t frameRotation) {
  std::shared_ptr<nv::NativePipeline> pipeline;
  {
    std::lock_guard<std::mutex> guard(loaded->compileMutex);
    const nv::ImageView& view = image->view();
    // A frame-declared matrix replaces the configured one for this plan: the
    // config is static, while the matrix describes the source in front of the
    // lens. The plan remembers which matrix it was built with, so a source that
    // stops declaring one goes back to the configured matrix instead of keeping
    // a stale conversion.
    const std::optional<nv::YuvMatrix> effective =
        matrixOverride.has_value() ? matrixOverride : loaded->preprocess.colorMatrix;
    const bool matrixDiffers =
        !loaded->planMatrix.has_value() != !effective.has_value() ||
        (effective.has_value() &&
         (loaded->planMatrix->space != effective->space ||
          loaded->planMatrix->range != effective->range));
    if (!loaded->plan.valid() || !loaded->sourceKnown ||
        loaded->sourceWidth != view.width || loaded->sourceHeight != view.height ||
        loaded->sourceFormat != view.format || matrixDiffers) {
      nv::PreprocessOptions preprocess = loaded->preprocess;
      preprocess.colorMatrix = effective;
      loaded->plan = nv::PreprocessPlan::compile(view, preprocess);
      loaded->pipeline = nv::nativePipeline(loaded->plan);
      loaded->planMatrix = effective;
      loaded->sourceKnown = true;
      loaded->sourceWidth = view.width;
      loaded->sourceHeight = view.height;
      loaded->sourceFormat = view.format;
    }
    pipeline = loaded->pipeline;
  }

  const nv::ImageOutputSpec& output = pipeline->output();
  nv::TensorBuffer scratch = nv::TensorBuffer::alloc(output.shape, output.dtype);

  ni::NativeDetectOptions native;
  // A camera buffer that is not upright makes a detector see a worse picture, so
  // the tensor is straightened and the boxes come back through the inverse turn.
  // YOLO and DB both decode in tensor space, so both can undo it; the remaining
  // families are trained and used on frames their host already orients, and
  // pretending otherwise would move their boxes without a tested mapping. For
  // OCR this is load-bearing in a second way: the recogniser crops the raw
  // buffer, so DB must hand it lines in the buffer's own coordinates or every
  // crop is sideways text.
  const std::int32_t rotation = ((frameRotation % 360) + 360) % 360;
  if (rotation != 0 &&
      (loaded->type == DetectorType::YOLO || loaded->type == DetectorType::PADDLE_DB)) {
    native.tensorQuarters = rotation / 90;
  }
  native.run.inputName = loaded->inputName;
  // DetectOptions no longer carries output selection: the session was created
  // for the model's declared inputs and outputs, and the decoder only needs the
  // tensor that holds the boxes.
  native.run.outputNames = {};
  native.outputName = params.outputName;
  native.detection.scoreThreshold = params.scoreThreshold;
  native.detection.iouThreshold = params.iouThreshold;
  native.detection.maxDetections = params.maxDetections;
  native.detection.endToEnd = params.endToEnd;
  // Before NMS and before the cap, which is the whole point: see DetectionOptions.
  native.detection.classes = params.classes;
  native.dbDetection.scoreThreshold = params.scoreThreshold;
  native.dbDetection.maxDetections = params.maxDetections;
  native.documentQuad.normalized = loaded->normalizedCoordinates;
  native.documentMask = loaded->documentMask;
  native.movenet.normalized = loaded->normalizedCoordinates;
  native.blazeface.scoreThreshold = params.scoreThreshold;
  native.blazeface.iouThreshold = params.iouThreshold;
  native.blazeface.maxDetections = params.maxDetections;
  native.blazeface.activation = loaded->blazefaceActivation;
  switch (loaded->type) {
    case DetectorType::PADDLE_DB:
      native.mode = ni::NativeDetectOptions::Mode::PaddleDb;
      break;
    case DetectorType::DOCUMENT_QUAD:
      native.mode = ni::NativeDetectOptions::Mode::DocumentQuad;
      break;
    case DetectorType::DOCUMENT_MASK:
      native.mode = ni::NativeDetectOptions::Mode::DocumentMask;
      break;
    case DetectorType::BLAZEFACE:
      native.mode = ni::NativeDetectOptions::Mode::BlazeFace;
      if (loaded->outputName.empty() || loaded->auxOutputName.empty()) {
        return core::NativeError{core::Error::Code::InvalidArgument,
                               "blazeface needs outputName and auxOutputName"};
      }
      native.run.outputNames = {loaded->outputName, loaded->auxOutputName};
      break;
    case DetectorType::MOVENET:
      native.mode = ni::NativeDetectOptions::Mode::MoveNet;
      break;
    case DetectorType::YOLO:
      native.mode = ni::NativeDetectOptions::Mode::Yolo;
      break;
  }

  auto result = ni::runOnImageDetect(*pipeline, *image, scratch, *loaded->session, native);
  if (const core::NativeError* error = std::get_if<core::NativeError>(&result)) {
    return *error;
  }

  std::vector<models::Detection> boxes = std::get<std::vector<models::Detection>>(result);
  // The YOLO decoders already filtered, before suppression and the cap. This
  // pass stays as the one rule for the families that have no class notion to
  // filter (Paddle DB, document, face, pose) and would otherwise silently ignore
  // the option.
  if (!params.classes.empty()) {
    const std::vector<std::int32_t>& wanted = params.classes;
    boxes.erase(std::remove_if(boxes.begin(), boxes.end(),
                               [&wanted](const models::Detection& box) {
                                 return !std::binary_search(wanted.begin(), wanted.end(),
                                                            box.classId);
                               }),
                boxes.end());
  }
  return boxes;
}

std::vector<Detection> DetectorObject::runDetect(
    const std::shared_ptr<Loaded>& loaded,
    const std::shared_ptr<nv::NativeImage>& image, const DetectParams& params) {
  const auto decoded = decodeDetections(loaded, image, params);
  if (const core::NativeError* error = std::get_if<core::NativeError>(&decoded)) {
    // The JS-facing detect path keeps its throw: it runs on the caller's thread,
    // where a rejected promise is the natural place for the message to land.
    throw reject(error->message);
  }
  const std::vector<models::Detection>& decodedBoxes =
      std::get<std::vector<models::Detection>>(decoded);
  std::vector<Detection> detections;
  detections.reserve(decodedBoxes.size());
  for (const models::Detection& box : decodedBoxes) {
    const std::size_t index = static_cast<std::size_t>(box.classId);
    const std::string label = index < loaded->labels.size() ? loaded->labels[index] : "";
    std::optional<std::shared_ptr<HybridQuadSpec>> quad;
    if (box.quad.has_value()) {
      const models::Quad& q = *box.quad;
      quad = std::make_shared<QuadObject>(
          std::array<nitro_onnx::vision::PointF, 4>{q.p0, q.p1, q.p2, q.p3});
    }
    std::optional<std::vector<Keypoint>> keypoints;
    if (box.keypoints.has_value()) {
      std::vector<Keypoint> points;
      points.reserve(box.keypoints->size());
      for (const models::Keypoint& point : *box.keypoints) {
        points.emplace_back(static_cast<double>(point.point.x), static_cast<double>(point.point.y),
                            static_cast<double>(point.score), point.name);
      }
      keypoints = std::move(points);
    }
    detections.emplace_back(static_cast<double>(box.classId), label,
                            static_cast<double>(box.score), static_cast<double>(box.box.x0),
                            static_cast<double>(box.box.y0), static_cast<double>(box.box.x1),
                            static_cast<double>(box.box.y1), quad, keypoints);
  }
  return detections;
}

std::shared_ptr<Promise<std::vector<Detection>>> DetectorObject::detectImage(
    const std::shared_ptr<HybridImageSpec>& image, const std::optional<DetectOptions>& options) {
  if (image == nullptr) {
    return wire::rejectedNormalized<std::vector<Detection>>(
        std::make_exception_ptr(std::invalid_argument("detectImage: image is null")));
  }
  // Borrow the concrete handle once: the cast is the only way to reach the
  // pixels, and a foreign HybridObject must fail instead of crashing.
  const auto concrete = std::dynamic_pointer_cast<ImageObject>(image);
  if (concrete == nullptr) {
    return wire::rejectedNormalized<std::vector<Detection>>(std::make_exception_ptr(
        reject("detectImage: image was not created by this module")));
  }

  std::shared_ptr<Loaded> loaded;
  {
    const auto state = state_;
    std::lock_guard<std::mutex> guard(state->mutex);
    if (state->state != DetectorState::READY || state->loaded == nullptr) {
      return wire::rejectedNormalized<std::vector<Detection>>(std::make_exception_ptr(
          reject("detector is not ready; call loadFromFile/loadFromBytes first")));
    }
    loaded = state->loaded;
  }
  const DetectParams params = resolveParams(*loaded, options);
  const std::shared_ptr<nv::NativeImage> native = concrete->nativeImage();
  return wire::asyncWire<std::vector<Detection>>(
      [loaded, native, params]() { return runDetect(loaded, native, params); });
}

std::shared_ptr<Promise<std::vector<Detection>>> DetectorObject::detect(
    std::vector<std::uint8_t> bytes, std::string path,
    const std::optional<DetectOptions>& options) {
  std::shared_ptr<Loaded> loaded;
  {
    const auto state = state_;
    std::lock_guard<std::mutex> guard(state->mutex);
    if (state->state != DetectorState::READY || state->loaded == nullptr) {
      return wire::rejectedNormalized<std::vector<Detection>>(std::make_exception_ptr(
          reject("detector is not ready; call loadFromFile/loadFromBytes first")));
    }
    loaded = state->loaded;
  }
  const DetectParams params = resolveParams(*loaded, options);

  return wire::asyncWire<std::vector<Detection>>(
      [loaded, bytes = std::move(bytes), path = std::move(path), params]() {
        const std::vector<std::uint8_t> frame = bytes.empty() ? readFileBytes(path) : bytes;
        auto handle = imageFromBytes(frame);
        return runDetect(loaded, handle->nativeImage(), params);
      });
}

DetectorObject::StageBackend::StageBackend(std::shared_ptr<Loaded> loaded)
    : loaded_(std::move(loaded)) {}

core::NativeResult<std::vector<models::Detection>> DetectorObject::StageBackend::detect(
    const std::shared_ptr<nv::NativeImage>& image,
    const std::optional<nv::YuvMatrix>& frameMatrix, std::int32_t frameRotation) {
  if (loaded_ == nullptr) {
    return core::NativeError{core::Error::Code::InvalidArgument,
                             "detector stage: detector is not ready"};
  }
  if (image == nullptr) {
    return core::NativeError{core::Error::Code::InvalidArgument, "detector stage: image is null"};
  }

  const std::shared_ptr<Loaded> loaded = loaded_;

  // The stage carries no per-call options of its own: those are JS decisions and
  // the map is for frame values. The defaults captured at load are what a stage
  // runs with, so its output cannot differ from a detectImage without options.
  const DetectParams params = resolveParams(*loaded, std::nullopt);
  try {
    return decodeDetections(loaded, image, params, frameMatrix, frameRotation);
  } catch (const std::exception& error) {
    // The stage contract is a returned error, never a thrown one: a throw here
    // would cross into the camera's frame loop, which has no JS frame to reject.
    return core::NativeError{core::Error::Code::InternalError, error.what()};
  }
}

double DetectorObject::getStageHandle() {
  std::shared_ptr<Loaded> loaded;
  {
    std::lock_guard<std::mutex> guard(state_->mutex);
    if (state_->state == DetectorState::READY && state_->loaded != nullptr) {
      loaded = state_->loaded;
    }
  }
  if (loaded == nullptr) {
    // No model, no handle: installing 0 reports the stage as missing instead of
    // failing every frame with "not ready".
    return 0.0;
  }

  std::lock_guard<std::mutex> guard(stageMutex);
  if (stageHandle_ == 0 || stageLoaded_ != loaded) {
    stage = std::make_shared<ni::DetectorStage>(std::make_shared<StageBackend>(loaded));
    stageLoaded_ = std::move(loaded);
    stageHandle_ = nv::stageHandleOf(stage);
  }
  return static_cast<double>(stageHandle_);
}

}  // namespace margelo::nitro::onnx::vision
