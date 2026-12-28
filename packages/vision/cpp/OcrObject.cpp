#include "OcrObject.hpp"

#include "QuadObject.hpp"

#include <NitroModules/ArrayBuffer.hpp>
#include <NitroModules/Promise.hpp>

#include "error_wire.hpp"
#include "EvidenceWire.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "ImageObject.hpp"
#include "VisionConversions.hpp"
#include "internal/yuv.hpp"
#include "nitro_onnx/vision/image_buffer.hpp"
#include "nitro_onnx/vision/pixel_format.hpp"
#include "VisionIo.hpp"
#include "nitro_onnx/session/serialized_session.hpp"
#include "nitro_onnx/session/native_session.hpp"
#include "SessionOptions.hpp"

#include "nitro_onnx/core/native_result.hpp"
#include "nitro_onnx/core/session.hpp"
#include "nitro_onnx/core/tensor.hpp"
#include "nitro_onnx/core/tensor_view.hpp"
#include "nitro_onnx/models/classification.hpp"
#include "nitro_onnx/models/ocr.hpp"
#include "nitro_onnx/vision/error.hpp"
#include "nitro_onnx/vision/tensor_buffer.hpp"
#include "nitro_onnx/vision/warp.hpp"

namespace margelo::nitro::onnx::vision {

namespace core = nitro_onnx::core;
namespace nv = nitro_onnx::vision;
namespace ni = nitro_onnx::integration;
namespace ns = nitro_onnx::session;
namespace models = nitro_onnx::models;

namespace {

nitro_onnx::vision::Error reject(std::string message) {
  return nitro_onnx::vision::Error(nitro_onnx::vision::Error::Code::InvalidArgument,
                                    std::move(message));
}

std::int32_t integerWithin(const std::optional<double>& value, std::int32_t fallback,
                           const char* name) {
  if (!value.has_value()) {
    return fallback;
  }
  if (!std::isfinite(*value) || *value < 0.0 ||
      *value > static_cast<double>(std::numeric_limits<std::int32_t>::max()) ||
      *value != std::trunc(*value)) {
    throw std::invalid_argument(std::string(name) + " must be a non-negative integer");
  }
  return static_cast<std::int32_t>(*value);
}

struct ModelInput {
  std::int32_t height = 48;
  std::int32_t width = 0;
  // PaddleOCR's dynamic width is derived from the crop, so an unbounded aspect
  // ratio must not be allowed to allocate an arbitrarily wide tensor.
  std::int32_t maxWidth = 4096;
  nv::TensorLayout layout = nv::TensorLayout::NCHW;
};

ModelInput readModelInput(const core::TensorInfo& declared, const std::optional<OcrInput>& config) {
  if (declared.shape.size() != 4) {
    throw reject("model input '" + declared.name + "' is not a 4-D image tensor");
  }
  if (declared.shape[0] != 1 && declared.shape[0] != -1) {
    throw reject("model input '" + declared.name + "' must have a batch of 1");
  }
  if (declared.shape[1] == 3) {
    // NCHW
  } else if (declared.shape[3] == 3) {
    // NHWC
  } else {
    throw reject("model input '" + declared.name + "' needs exactly 3 channels");
  }

  ModelInput input;
  input.layout = declared.shape[1] == 3 ? nv::TensorLayout::NCHW : nv::TensorLayout::NHWC;
  if (config.has_value() && config->layout.has_value()) {
    input.layout = toNativeLayout(*config->layout);
    const std::int64_t channelAxis =
        input.layout == nv::TensorLayout::NCHW ? declared.shape[1] : declared.shape[3];
    if (channelAxis != 3) {
      throw reject("input layout disagrees with model input '" + declared.name + "'");
    }
  }

  const std::int64_t declaredHeight =
      input.layout == nv::TensorLayout::NCHW ? declared.shape[2] : declared.shape[1];
  const std::int64_t declaredWidth =
      input.layout == nv::TensorLayout::NCHW ? declared.shape[3] : declared.shape[2];
  // -1 is ONNX's dynamic marker. A zero extent is a malformed export, not a
  // width to derive: it would silently turn into the dynamic-width path below.
  if (declaredHeight == 0 || declaredWidth == 0) {
    throw reject("model input '" + declared.name + "' has a zero extent");
  }
  if (declaredHeight < -1 || declaredWidth < -1 ||
      declaredHeight > std::numeric_limits<std::int32_t>::max() ||
      declaredWidth > std::numeric_limits<std::int32_t>::max()) {
    throw reject("model input '" + declared.name + "' has an out-of-range extent");
  }
  const bool heightFixed = declaredHeight > 0;
  const bool widthFixed = declaredWidth > 0;

  // A recognition model's height is almost always a fixed 48. The width is the
  // one axis Paddle exports as dynamic, so an unknown width means "derive per
  // crop" rather than "fall back to a square".
  std::int32_t configuredHeight = 0;
  std::int32_t configuredWidth = 0;
  if (config.has_value() && config->height.has_value()) {
    configuredHeight = toExtent(*config->height, "input.height");
  }
  if (config.has_value() && config->width.has_value()) {
    configuredWidth = toExtent(*config->width, "input.width");
  }
  if (configuredHeight > 0) {
    if (heightFixed && configuredHeight != declaredHeight) {
      throw reject("input height disagrees with model input '" + declared.name + "'");
    }
    input.height = configuredHeight;
  } else {
    input.height = heightFixed ? static_cast<std::int32_t>(declaredHeight) : 48;
  }

  if (configuredWidth > 0) {
    if (widthFixed && configuredWidth != declaredWidth) {
      throw reject("input width disagrees with model input '" + declared.name + "'");
    }
    input.width = configuredWidth;
  } else if (widthFixed) {
    input.width = static_cast<std::int32_t>(declaredWidth);
  } else {
    input.width = 0;
  }

  // maxWidth bounds per-crop dynamic widths only. A fixed-width model ignores
  // it entirely, including 0 or a value below 320: there is no per-crop width
  // to bound, and a fixed export may legitimately be wider than the default.
  if (input.width == 0) {
    if (config.has_value() && config->maxWidth.has_value()) {
      input.maxWidth = toExtent(*config->maxWidth, "input.maxWidth");
      if (input.maxWidth < 320) {
        throw reject("input.maxWidth must be at least 320 for a dynamic-width model");
      }
    }
    if (input.maxWidth < 320) {
      throw reject("input.maxWidth must be at least 320 for a dynamic-width model");
    }
  }
  return input;
}

void applyNormalize(const std::optional<NormalizeConfig>& config, nv::NormalizeOptions& normalize) {
  // PaddleOCR recognition defaults: RGB, x/255, mean/std 0.5. Explicit fields
  // override them; an explicitly empty array means "skip that step".
  normalize.scale = 1.0f / 255.0f;
  normalize.meanNormalized = {0.5f, 0.5f, 0.5f};
  normalize.stdNormalized = {0.5f, 0.5f, 0.5f};
  if (!config.has_value()) {
    return;
  }
  if (config->scale.has_value()) {
    normalize.scale = static_cast<float>(*config->scale);
  }
  if (config->meanNormalized.has_value()) {
    normalize.meanNormalized.assign(config->meanNormalized->begin(),
                                    config->meanNormalized->end());
  }
  if (config->stdNormalized.has_value()) {
    normalize.stdNormalized.assign(config->stdNormalized->begin(),
                                   config->stdNormalized->end());
  }
}

TextRegion clippedRegion(const TextRegion& box, std::int32_t width, std::int32_t height) {
  TextRegion result = box;
  result.x0 = std::max(box.x0, 0.0);
  result.y0 = std::max(box.y0, 0.0);
  result.x1 = std::min(box.x1, static_cast<double>(width));
  result.y1 = std::min(box.y1, static_cast<double>(height));
  return result;
}

nv::Quad boxQuad(const TextRegion& box) {
  return {nv::PointF{.x = static_cast<float>(box.x0), .y = static_cast<float>(box.y0)},
          nv::PointF{.x = static_cast<float>(box.x1), .y = static_cast<float>(box.y0)},
          nv::PointF{.x = static_cast<float>(box.x1), .y = static_cast<float>(box.y1)},
          nv::PointF{.x = static_cast<float>(box.x0), .y = static_cast<float>(box.y1)}};
}

nv::Quad quadOf(const TextRegion& box) {
  if (!box.quad.has_value()) {
    return boxQuad(box);
  }
  const auto quad = std::dynamic_pointer_cast<QuadObject>(*box.quad);
  if (quad == nullptr) {
    throw std::invalid_argument("TextRegion.quad was not created by createQuad");
  }
  const auto& points = quad->points();
  return {points[0], points[1], points[2], points[3]};
}

nv::Quad clippedQuad(nv::Quad quad, std::int32_t width, std::int32_t height) {
  for (nv::PointF& p : quad) {
    p.x = std::clamp(p.x, 0.0f, static_cast<float>(width));
    p.y = std::clamp(p.y, 0.0f, static_cast<float>(height));
  }
  return quad;
}

double edgeLength(nv::PointF a, nv::PointF b) {
  const double dx = static_cast<double>(a.x) - b.x;
  const double dy = static_cast<double>(a.y) - b.y;
  return std::sqrt(dx * dx + dy * dy);
}

// Average of the two opposite sides: a quad is not necessarily a rectangle,
// and averaging keeps one distorted corner from deciding the whole width.
std::pair<double, double> quadExtent(const nv::Quad& quad) {
  return {0.5 * (edgeLength(quad[0], quad[1]) + edgeLength(quad[3], quad[2])),
          0.5 * (edgeLength(quad[0], quad[3]) + edgeLength(quad[1], quad[2]))};
}

nv::Quad rotate180(nv::Quad quad) {
  return {quad[2], quad[3], quad[0], quad[1]};
}

core::Tensor runModel(const ns::NativeSession& session, const std::string& inputName,
                      const std::string& outputName, const nv::TensorBuffer& input) {
  core::TensorView view;
  view.data = input.data();
  view.bytes = input.byteSize();
  view.shape = input.shape();
  view.dtype = input.dtype();
  const std::vector<std::string> outputNames =
      outputName.empty() ? std::vector<std::string>{} : std::vector<std::string>{outputName};
  auto result = session.run({inputName}, {view}, outputNames);
  if (const core::NativeError* error = std::get_if<core::NativeError>(&result)) {
    throw reject(error->message);
  }
  std::vector<core::Tensor>& outputs = std::get<std::vector<core::Tensor>>(result);
  if (outputs.empty()) {
    throw reject("model produced no output");
  }
  return std::move(outputs.front());
}

bool validQuad(const std::shared_ptr<HybridQuadSpec>& quad) {
  if (quad == nullptr) {
    return false;
  }
  return std::isfinite(quad->getX0()) && std::isfinite(quad->getY0()) &&
         std::isfinite(quad->getX1()) && std::isfinite(quad->getY1()) &&
         std::isfinite(quad->getX2()) && std::isfinite(quad->getY2()) &&
         std::isfinite(quad->getX3()) && std::isfinite(quad->getY3());
}

}  // namespace

OcrObject::OcrObject() : HybridObject(TAG) {}

DetectorState OcrObject::getState() {
  const auto state = state_;
  std::lock_guard<std::mutex> guard(state->mutex);
  return state->state;
}

DetectorState OcrObject::getClassifierState() {
  const auto state = state_;
  std::lock_guard<std::mutex> guard(state->mutex);
  return state->classifierState;
}

std::vector<std::string> OcrObject::getCharset() {
  const auto state = state_;
  std::lock_guard<std::mutex> guard(state->mutex);
  return state->loaded == nullptr ? std::vector<std::string>{} : state->loaded->charset;
}

std::vector<std::string> OcrObject::getClassifierLabels() {
  const auto state = state_;
  std::lock_guard<std::mutex> guard(state->mutex);
  return state->classifier == nullptr ? std::vector<std::string>{}
                                      : state->classifier->labels;
}

void OcrObject::unload() {
  const auto state = state_;
  std::lock_guard<std::mutex> guard(state->mutex);
  ++state->generation;
  ++state->classifierGeneration;
  state->loaded.reset();
  state->classifier.reset();
  state->state = DetectorState::IDLE;
  state->classifierState = DetectorState::IDLE;
}

std::vector<ExecutionEvidence> OcrObject::executionEvidence() {
  const auto state = state_;
  std::lock_guard<std::mutex> guard(state->mutex);
  std::vector<ExecutionEvidence> out;
  if (state->state == DetectorState::READY && state->loaded != nullptr &&
      state->loaded->session) {
    auto& session = state->loaded->session;
    session->finishProfiling();
    appendSpecEvidence(out, session->executionEvidence());
  }
  if (state->classifierState == DetectorState::READY && state->classifier != nullptr &&
      state->classifier->session) {
    auto& session = state->classifier->session;
    session->finishProfiling();
    appendSpecEvidence(out, session->executionEvidence());
  }
  return out;
}

std::shared_ptr<Promise<void>> OcrObject::loadFromFile(
    const std::string& path, const std::optional<OcrConfig>& config) {
  if (path.empty()) {
    return wire::rejectedNormalized<void>(
        std::make_exception_ptr(std::invalid_argument("loadFromFile: path is empty")));
  }
  return load({}, path, config);
}

std::shared_ptr<Promise<void>> OcrObject::loadFromBytes(
    const std::shared_ptr<ArrayBuffer>& bytes, const std::optional<OcrConfig>& config) {
  if (bytes == nullptr || bytes->size() == 0) {
    return wire::rejectedNormalized<void>(
        std::make_exception_ptr(std::invalid_argument("loadFromBytes: bytes are empty")));
  }
  std::vector<std::uint8_t> staged(bytes->size());
  std::memcpy(staged.data(), bytes->data(), staged.size());
  return load(std::move(staged), {}, config);
}

std::shared_ptr<Promise<void>> OcrObject::load(std::vector<std::uint8_t> bytes, std::string path,
                                               const std::optional<OcrConfig>& config) {
  if (!config.has_value() || config->charset.empty()) {
    return wire::rejectedNormalized<void>(std::make_exception_ptr(
        reject("OcrConfig.charset is required: a recognition output cannot be mapped without it")));
  }
  const OcrConfig& declared = *config;
  const std::int32_t blankIndex = integerWithin(declared.blankIndex, 0, "blankIndex");
  const bool softmax = declared.softmax.value_or(false);
  const std::string inputName = declared.inputName.value_or(std::string{});
  const std::string outputName = declared.outputName.value_or(std::string{});

  core::SessionOptions sessionOptions = toCoreOptions(declared.session, declared.provider);

  const auto state = state_;
  std::uint64_t generation = 0;
  {
    std::lock_guard<std::mutex> guard(state->mutex);
    generation = ++state->generation;
    if (state->loaded == nullptr) {
      state->state = DetectorState::LOADING;
    }
  }

  return wire::asyncWireVoid([bytes = std::move(bytes), path = std::move(path),
                               sessionOptions = std::move(sessionOptions), declared, inputName,
                               outputName, blankIndex, softmax, generation, state]() {
    try {
      std::shared_ptr<core::Session> session;
      if (!bytes.empty()) {
        session = std::make_shared<core::Session>(bytes.data(), bytes.size(), sessionOptions);
      } else {
        std::vector<std::uint8_t> model = readFileBytes(path);
        session = std::make_shared<core::Session>(model.data(), model.size(), sessionOptions);
      }

      auto loaded = std::make_shared<Loaded>();
      loaded->session = ns::serializedSession(ns::coreBackedSession(std::move(session)));
      loaded->charset = declared.charset;
      loaded->inputName = inputName;
      loaded->outputName = outputName;
      loaded->blankIndex = blankIndex;
      loaded->softmax = softmax;

      const std::vector<core::TensorInfo>& inputs = loaded->session->inputs();
      if (inputs.empty()) {
        throw reject("model declares no input");
      }
      const core::TensorInfo* input = nullptr;
      for (const core::TensorInfo& info : inputs) {
        if (inputName.empty() || info.name == inputName) {
          input = &info;
          break;
        }
      }
      if (input == nullptr) {
        throw reject("model has no input named '" + inputName + "'");
      }
      if (input->dtype != core::DType::Float32) {
        throw reject("model input '" + input->name + "' is not float32");
      }
      loaded->inputName = input->name;
      if (outputName.empty() && !loaded->session->outputs().empty()) {
        loaded->outputName = loaded->session->outputs().front().name;
      }

      const ModelInput shape = readModelInput(*input, declared.input);
      loaded->input.height = shape.height;
      loaded->input.width = shape.width;
      loaded->input.maxWidth = shape.maxWidth;
      loaded->input.layout = shape.layout;
      applyNormalize(declared.input.has_value() ? declared.input->normalize : std::nullopt,
                     loaded->input.normalize);

      // When the output shape is static, a charset that cannot address every
      // class is a config bug found at load, not after the first crop.
      if (!outputName.empty()) {
        bool found = false;
        for (const core::TensorInfo& output : loaded->session->outputs()) {
          if (output.name != outputName) {
            continue;
          }
          found = true;
          if (!output.shape.empty() && output.shape.back() >= 0 &&
              output.shape.back() != static_cast<std::int64_t>(loaded->charset.size()) + 1) {
            throw reject("output '" + output.name + "' has " +
                         std::to_string(output.shape.back()) +
                         " classes but the charset has " + std::to_string(loaded->charset.size()) +
                         " entries plus one blank");
          }
          break;
        }
        if (!found) {
          throw reject("model has no output named '" + outputName + "'");
        }
      }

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
        state->state = state->loaded != nullptr ? DetectorState::READY : DetectorState::FAILED;
      }
      throw;
    }
  });
}

std::shared_ptr<Promise<void>> OcrObject::loadClassifierFromFile(
    const std::string& path, const std::optional<OcrClassifierConfig>& config) {
  if (path.empty()) {
    return wire::rejectedNormalized<void>(
        std::make_exception_ptr(std::invalid_argument("loadClassifierFromFile: path is empty")));
  }
  return loadClassifier({}, path, config);
}

std::shared_ptr<Promise<void>> OcrObject::loadClassifierFromBytes(
    const std::shared_ptr<ArrayBuffer>& bytes,
    const std::optional<OcrClassifierConfig>& config) {
  if (bytes == nullptr || bytes->size() == 0) {
    return wire::rejectedNormalized<void>(
        std::make_exception_ptr(std::invalid_argument("loadClassifierFromBytes: bytes are empty")));
  }
  std::vector<std::uint8_t> staged(bytes->size());
  std::memcpy(staged.data(), bytes->data(), staged.size());
  return loadClassifier(std::move(staged), {}, config);
}

std::shared_ptr<Promise<void>> OcrObject::loadClassifier(
    std::vector<std::uint8_t> bytes, std::string path,
    const std::optional<OcrClassifierConfig>& config) {
  OcrClassifierConfig declared = config.value_or(OcrClassifierConfig{});
  const std::string inputName = declared.inputName.value_or(std::string{});
  const std::string outputName = declared.outputName.value_or(std::string{});
  std::vector<std::string> labels = declared.labels.value_or(std::vector<std::string>{"0", "180"});
  if (labels.size() != 2) {
    return wire::rejectedNormalized<void>(std::make_exception_ptr(
        reject("classifier labels must have exactly two entries (0 and 180)")));
  }
  // The classifier is deliberately separate from the recogniser: a rec reload
  // must not drop it, and a failed classifier load must not poison an OCR that
  // is already serving.
  OcrInput input = declared.input.value_or(OcrInput{});
  if (!input.height.has_value()) {
    input.height = 48.0;
  }
  if (!input.width.has_value()) {
    input.width = 192.0;
  }
  declared.input = input;

  core::SessionOptions sessionOptions = toCoreOptions(declared.session, declared.provider);

  const auto state = state_;
  std::uint64_t generation = 0;
  {
    std::lock_guard<std::mutex> guard(state->mutex);
    generation = ++state->classifierGeneration;
    if (state->classifier == nullptr) {
      state->classifierState = DetectorState::LOADING;
    }
  }

  return wire::asyncWireVoid([bytes = std::move(bytes), path = std::move(path),
                               sessionOptions = std::move(sessionOptions), declared, inputName,
                               outputName, labels, generation, state]() {
    try {
      std::shared_ptr<core::Session> session;
      if (!bytes.empty()) {
        session = std::make_shared<core::Session>(bytes.data(), bytes.size(), sessionOptions);
      } else {
        std::vector<std::uint8_t> model = readFileBytes(path);
        session = std::make_shared<core::Session>(model.data(), model.size(), sessionOptions);
      }

      auto loaded = std::make_shared<ClassifierLoaded>();
      loaded->session = ns::serializedSession(ns::coreBackedSession(std::move(session)));
      loaded->labels = labels;
      loaded->inputName = inputName;
      loaded->outputName = outputName;

      const std::vector<core::TensorInfo>& inputs = loaded->session->inputs();
      if (inputs.empty()) {
        throw reject("classifier model declares no input");
      }
      const core::TensorInfo* input = nullptr;
      for (const core::TensorInfo& info : inputs) {
        if (inputName.empty() || info.name == inputName) {
          input = &info;
          break;
        }
      }
      if (input == nullptr) {
        throw reject("classifier model has no input named '" + inputName + "'");
      }
      if (input->dtype != core::DType::Float32) {
        throw reject("classifier input '" + input->name + "' is not float32");
      }
      loaded->inputName = input->name;
      if (loaded->outputName.empty() && !loaded->session->outputs().empty()) {
        loaded->outputName = loaded->session->outputs().front().name;
      }

      const ModelInput shape = readModelInput(*input, declared.input);
      loaded->input.height = shape.height;
      loaded->input.width = shape.width;
      loaded->input.layout = shape.layout;
      applyNormalize(declared.input.has_value() ? declared.input->normalize : std::nullopt,
                     loaded->input.normalize);

      if (!loaded->outputName.empty()) {
        bool found = false;
        for (const core::TensorInfo& output : loaded->session->outputs()) {
          if (output.name != loaded->outputName) {
            continue;
          }
          found = true;
          if (!output.shape.empty() && output.shape.back() >= 0 &&
              output.shape.back() != 2) {
            throw reject("classifier output '" + output.name + "' must have two classes");
          }
          break;
        }
        if (!found) {
          throw reject("classifier model has no output named '" + loaded->outputName + "'");
        }
      }

      {
        std::lock_guard<std::mutex> guard(state->mutex);
        if (generation != state->classifierGeneration) {
          throw reject("classifier load superseded by a newer request");
        }
        state->classifier = std::move(loaded);
        state->classifierState = DetectorState::READY;
      }
    } catch (...) {
      std::lock_guard<std::mutex> guard(state->mutex);
      if (generation == state->classifierGeneration) {
        state->classifierState =
            state->classifier != nullptr ? DetectorState::READY : DetectorState::FAILED;
      }
      throw;
    }
  });
}

std::shared_ptr<Promise<std::vector<TextLine>>> OcrObject::recognizeImage(
    const std::shared_ptr<HybridImageSpec>& image, const std::vector<TextRegion>& boxes) {
  if (image == nullptr) {
    return wire::rejectedNormalized<std::vector<TextLine>>(
        std::make_exception_ptr(std::invalid_argument("recognizeImage: image is null")));
  }
  const auto concrete = std::dynamic_pointer_cast<ImageObject>(image);
  if (concrete == nullptr) {
    return wire::rejectedNormalized<std::vector<TextLine>>(std::make_exception_ptr(
        reject("recognizeImage: image was not created by this module")));
  }

  std::shared_ptr<Loaded> loaded;
  {
    const auto state = state_;
    std::lock_guard<std::mutex> guard(state->mutex);
    if (state->state != DetectorState::READY || state->loaded == nullptr) {
      return wire::rejectedNormalized<std::vector<TextLine>>(std::make_exception_ptr(
          reject("ocr is not ready; call loadFromFile/loadFromBytes first")));
    }
    loaded = state->loaded;
  }

  // Validate once on the JS thread: NaN or an inverted box is a caller error and
  // should reject before a worker starts decoding anything.
  for (const TextRegion& box : boxes) {
    if (!std::isfinite(box.x0) || !std::isfinite(box.y0) || !std::isfinite(box.x1) ||
        !std::isfinite(box.y1) || !(box.x1 > box.x0) || !(box.y1 > box.y0)) {
      return wire::rejectedNormalized<std::vector<TextLine>>(std::make_exception_ptr(
          reject("boxes must be finite, non-empty source-pixel rectangles")));
    }
    if (box.quad.has_value() && !validQuad(*box.quad)) {
      return wire::rejectedNormalized<std::vector<TextLine>>(std::make_exception_ptr(
          reject("quad corners must be finite source-pixel points")));
    }
  }

  std::shared_ptr<ClassifierLoaded> classifier;
  {
    const auto state = state_;
    std::lock_guard<std::mutex> guard(state->mutex);
    if (state->classifierState != DetectorState::IDLE &&
        state->classifierState != DetectorState::READY) {
      return wire::rejectedNormalized<std::vector<TextLine>>(std::make_exception_ptr(
          reject("classifier is not ready; fix the classifier load or remove it")));
    }
    classifier = state->classifier;
  }

  const std::shared_ptr<nv::NativeImage> native = concrete->nativeImage();
  return wire::asyncWire<std::vector<TextLine>>(
      [loaded, classifier, native, boxes]() { return recognize(loaded, classifier, native, boxes); });
}

std::vector<TextLine> OcrObject::recognize(
    const std::shared_ptr<Loaded>& loaded,
    const std::shared_ptr<ClassifierLoaded>& classifier,
    const std::shared_ptr<nv::NativeImage>& image,
    const std::vector<TextRegion>& boxes, const nitro_onnx::integration::OcrStageOptions& options) {
  if (boxes.empty()) {
    return {};
  }
  const nv::ImageView& source = image->view();

  // The camera path hands this stage YUV, and a projective sample cannot read a
  // chroma plane: convert once at full resolution, then warp the packed copy.
  // The matrix is required rather than defaulted, because the frame's own colour
  // metadata is already gone and a guess shows up as wrong colours, not as an
  // error. The copy only exists for subsampled sources, so a decoded image pays
  // nothing.
  std::optional<nv::ImageBuffer> converted;
  if (nv::isSubsampled(nv::describe(source.format))) {
    if (!options.colorMatrix.has_value()) {
      throw reject(
          "a subsampled source needs an explicit colorMatrix on this stage, "
          "{ space: \"bt601\" | \"bt709\", range: \"limited\" | \"full\" }");
    }
    converted = nv::ImageBuffer::alloc(source.width, source.height, nv::PixelFormat::RGB888);
    nv::internal::convertYuvToRgb(source, *options.colorMatrix, converted->mutableView());
  }
  const nv::ImageView& view = converted.has_value() ? converted->view() : source;
  std::vector<TextLine> lines;
  lines.reserve(boxes.size());

  for (const TextRegion& input : boxes) {
    TextRegion box = clippedRegion(input, view.width, view.height);
    if (!(box.x1 > box.x0) || !(box.y1 > box.y0)) {
      throw reject("a box lies entirely outside the image");
    }

    nv::Quad quad = clippedQuad(quadOf(input), view.width, view.height);
    // A detector reading a frame the camera handed over rotated reports
    // horizontal text as a tall, narrow line: the character stack runs along the
    // long axis. Warping that geometry as-is squeezes the line across its own
    // height, so the recogniser sees a turned, stretched crop and answers with
    // blank text. Rotating the corners by one puts the long axis on the output's
    // x axis, which is the crop PaddleOCR's rotate step produces.
    //
    // Which end reads first depends on the turn the host applied. `frameRotation`
    // is clockwise degrees to upright, so with 90 the upright x axis runs up the
    // buffer's y axis (read backwards) and with 270 it runs down it. Without the
    // key the camera is assumed to hand over a 90°-turned buffer, the case this
    // package's own Android view produces.
    {
      const auto raw = quadExtent(quad);
      if (raw.second > raw.first) {
        const bool forward = options.frameRotation.has_value() &&
                             ((*options.frameRotation % 360) + 360) % 360 == 270;
        quad = forward ? nv::Quad{quad[1], quad[2], quad[3], quad[0]}
                       : nv::Quad{quad[3], quad[0], quad[1], quad[2]};
      }
    }
    const auto extent = quadExtent(quad);
    const double boxWidth = extent.first;
    const double boxHeight = extent.second;
    if (!(boxWidth > 0.0) || !(boxHeight > 0.0)) {
      throw reject("quad has no usable extent");
    }
    if (input.quad.has_value()) {
      // The recogniser samples this quad; return the same geometry so a caller
      // cannot see a corner that was never used, or the unrotated original.
      box.quad = std::make_shared<QuadObject>(quad);
    }

    // PaddleOCR feeds one line at a time and derives the width from the aspect
    // ratio, with 320 as the minimum. Do the arithmetic in double and check the
    // result before narrowing: a tall, thin quad can otherwise overflow int32 or
    // ask for a tensor far larger than the model needs.
    std::int32_t width = loaded->input.width;
    if (width == 0) {
      const double target = static_cast<double>(loaded->input.height) * (boxWidth / boxHeight);
      if (!std::isfinite(target) || target <= 0.0) {
        throw reject("crop has an invalid aspect ratio");
      }
      const double rounded = std::max(std::ceil(target), 320.0);
      if (rounded > static_cast<double>(loaded->input.maxWidth)) {
        throw reject("crop needs width " + std::to_string(rounded) +
                     " but input.maxWidth is " + std::to_string(loaded->input.maxWidth) +
                     "; raise it for unusually long lines");
      }
      width = static_cast<std::int32_t>(rounded);
    }

    int rotation = 0;
    if (classifier != nullptr) {
      nv::WarpOptions cls;
      cls.width = classifier->input.width;
      cls.height = classifier->input.height;
      cls.layout = classifier->input.layout;
      cls.normalize = classifier->input.normalize;
      if (!(cls.width > 0) || !(cls.height > 0)) {
        throw reject("classifier input has no usable extent");
      }
      nv::TensorBuffer tensor = nv::warpQuadToTensor(view, quad, cls);
      const core::Tensor output =
          runModel(*classifier->session, classifier->inputName, classifier->outputName, tensor);
      core::TensorView outputView;
      outputView.data = output.data();
      outputView.bytes = output.byteSize();
      outputView.shape = output.shape();
      outputView.dtype = output.dtype();
      const auto ranked = models::classify(
          outputView, classifier->labels,
          models::ClassifyOptions{.softmax = false, .topK = 1});
      if (!ranked.empty() && ranked.front().index == 1) {
        rotation = 180;
        quad = rotate180(quad);
      }
    }

    nv::WarpOptions rec;
    rec.width = width;
    rec.height = loaded->input.height;
    rec.layout = loaded->input.layout;
    rec.normalize = loaded->input.normalize;
    nv::TensorBuffer tensor = nv::warpQuadToTensor(view, quad, rec);
    const core::Tensor output =
        runModel(*loaded->session, loaded->inputName, loaded->outputName, tensor);

    core::TensorView outputView;
    outputView.data = output.data();
    outputView.bytes = output.byteSize();
    outputView.shape = output.shape();
    outputView.dtype = output.dtype();

    const models::Recognition decoded = models::decodeCtc(
        outputView, loaded->charset,
        models::RecognitionOptions{.blankIndex = loaded->blankIndex, .softmax = loaded->softmax});

    TextLine line;
    line.text = decoded.text;
    line.score = static_cast<double>(decoded.score);
    line.box = box;
    line.rotation = rotation;
    lines.push_back(std::move(line));
  }
  return lines;
}

OcrObject::StageBackend::StageBackend(std::shared_ptr<Loaded> loaded,
                                      std::shared_ptr<ClassifierLoaded> classifier)
    : loaded_(std::move(loaded)), classifier_(std::move(classifier)) {}

core::NativeResult<std::vector<models::RecognizedLine>> OcrObject::StageBackend::recognize(
    const std::shared_ptr<nv::NativeImage>& image,
    const std::vector<nitro_onnx::integration::OcrRegion>& regions,
    const nitro_onnx::integration::OcrStageOptions& options) {
  if (loaded_ == nullptr) {
    return core::NativeError{core::Error::Code::InvalidArgument,
                             "ocr is not ready; call loadFromFile/loadFromBytes first"};
  }

  const std::shared_ptr<Loaded> loaded = loaded_;
  const std::shared_ptr<ClassifierLoaded> classifier = classifier_;

  if (image == nullptr) {
    return core::NativeError{core::Error::Code::InvalidArgument, "ocr stage got a null image"};
  }

  // Recognition speaks in the generated TextRegion. The detector's quad travels
  // with it: a DB line that runs vertically in the frame has to be rectified by
  // the warp, and the axis-aligned bounds alone lose that geometry.
  std::vector<TextRegion> boxes;
  boxes.reserve(regions.size());
  for (const auto& region : regions) {
    std::optional<std::shared_ptr<HybridQuadSpec>> quad;
    if (region.quad.has_value()) {
      quad = std::make_shared<QuadObject>(*region.quad);
    }
    boxes.emplace_back(region.bounds.x0, region.bounds.y0, region.bounds.x1, region.bounds.y1,
                       std::move(quad));
  }

  try {
    // Qualified: `StageBackend::recognize` shadows the outer class's static
    // recognise, and an unqualified call resolves to the one being defined.
    const std::vector<TextLine> lines =
        OcrObject::recognize(loaded, classifier, image, boxes, options);
    std::vector<models::RecognizedLine> converted;
    converted.reserve(lines.size());
    for (const auto& line : lines) {
      models::RecognizedLine entry;
      entry.text = line.text;
      entry.score = static_cast<float>(line.score);
      entry.box.x0 = static_cast<float>(line.box.x0);
      entry.box.y0 = static_cast<float>(line.box.y0);
      entry.box.x1 = static_cast<float>(line.box.x1);
      entry.box.y1 = static_cast<float>(line.box.y1);
      entry.rotation = static_cast<std::int32_t>(line.rotation);
      converted.push_back(std::move(entry));
    }
    return converted;
  } catch (const std::exception& error) {
    // Never throw across the stage boundary: this runs on the camera worker,
    // which has no JS frame to reject.
    return core::NativeError{core::Error::Code::InternalError, error.what()};
  }
}

double OcrObject::getStageHandle() {
  std::shared_ptr<Loaded> loaded;
  std::shared_ptr<ClassifierLoaded> classifier;
  {
    std::lock_guard<std::mutex> guard(state_->mutex);
    if (state_->state != DetectorState::READY || state_->loaded == nullptr) {
      return 0.0;
    }
    if (state_->classifierState != DetectorState::IDLE &&
        state_->classifierState != DetectorState::READY) {
      return 0.0;
    }
    loaded = state_->loaded;
    classifier = state_->classifier;
  }

  std::lock_guard<std::mutex> guard(stageMutex);
  if (stageHandle_ == 0 || stageLoaded_ != loaded || stageClassifier_ != classifier) {
    stage = std::make_shared<ni::OcrStage>(
        std::make_shared<StageBackend>(loaded, classifier));
    stageLoaded_ = std::move(loaded);
    stageClassifier_ = std::move(classifier);
    stageHandle_ = nv::stageHandleOf(stage);
  }
  return static_cast<double>(stageHandle_);
}

}  // namespace margelo::nitro::onnx::vision
