#include "OcrObject.hpp"

#include <NitroModules/ArrayBuffer.hpp>
#include <NitroModules/Promise.hpp>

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
#include "VisionIo.hpp"
#include "session/CoreBackedSession.hpp"
#include "session/SessionOptions.hpp"

#include "nitro_onnx/core/native_result.hpp"
#include "nitro_onnx/core/tensor.hpp"
#include "nitro_onnx/integration/native_run_on_image.hpp"
#include "nitro_onnx/models/ocr.hpp"
#include "nitro_onnx/session/native_session.hpp"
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

std::runtime_error reject(std::string message) {
  return std::runtime_error(std::move(message));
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
  nv::TensorLayout layout = nv::TensorLayout::NCHW;
};

ModelInput readModelInput(const core::TensorInfo& declared, const std::optional<OcrInput>& config) {
  if (declared.shape.size() != 4) {
    throw reject("model input '" + declared.name + "' is not a 4-D image tensor");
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
  TextRegion result;
  result.x0 = std::max(box.x0, 0.0);
  result.y0 = std::max(box.y0, 0.0);
  result.x1 = std::min(box.x1, static_cast<double>(width));
  result.y1 = std::min(box.y1, static_cast<double>(height));
  return result;
}

}  // namespace

OcrObject::OcrObject() : HybridObject(TAG) {}

DetectorState OcrObject::getState() {
  std::lock_guard<std::mutex> guard(stateMutex_);
  return state_;
}

std::vector<std::string> OcrObject::getCharset() {
  std::lock_guard<std::mutex> guard(stateMutex_);
  return loaded_ == nullptr ? std::vector<std::string>{} : loaded_->charset;
}

std::shared_ptr<Promise<void>> OcrObject::loadFromFile(
    const std::string& path, const std::optional<OcrConfig>& config) {
  if (path.empty()) {
    return Promise<void>::rejected(
        std::make_exception_ptr(std::invalid_argument("loadFromFile: path is empty")));
  }
  return load({}, path, config);
}

std::shared_ptr<Promise<void>> OcrObject::loadFromBytes(
    const std::shared_ptr<ArrayBuffer>& bytes, const std::optional<OcrConfig>& config) {
  if (bytes == nullptr || bytes->size() == 0) {
    return Promise<void>::rejected(
        std::make_exception_ptr(std::invalid_argument("loadFromBytes: bytes are empty")));
  }
  std::vector<std::uint8_t> staged(bytes->size());
  std::memcpy(staged.data(), bytes->data(), staged.size());
  return load(std::move(staged), {}, config);
}

std::shared_ptr<Promise<void>> OcrObject::load(std::vector<std::uint8_t> bytes, std::string path,
                                               const std::optional<OcrConfig>& config) {
  if (!config.has_value() || config->charset.empty()) {
    return Promise<void>::rejected(std::make_exception_ptr(
        reject("OcrConfig.charset is required: a recognition output cannot be mapped without it")));
  }
  const OcrConfig& declared = *config;
  const std::int32_t blankIndex = integerWithin(declared.blankIndex, 0, "blankIndex");
  const bool softmax = declared.softmax.value_or(false);
  const std::string inputName = declared.inputName.value_or(std::string{});
  const std::string outputName = declared.outputName.value_or(std::string{});

  core::SessionOptions sessionOptions = toCoreOptions(declared.session);

  std::uint64_t generation = 0;
  {
    std::lock_guard<std::mutex> guard(stateMutex_);
    generation = ++loadGeneration_;
    if (loaded_ == nullptr) {
      state_ = DetectorState::LOADING;
    }
  }

  return Promise<void>::async([bytes = std::move(bytes), path = std::move(path),
                               sessionOptions = std::move(sessionOptions), declared, inputName,
                               outputName, blankIndex, softmax, generation, this]() {
    try {
      std::shared_ptr<core::Session> session;
      if (!bytes.empty()) {
        session = std::make_shared<core::Session>(bytes.data(), bytes.size(), sessionOptions);
      } else {
        std::vector<std::uint8_t> model = readFileBytes(path);
        session = std::make_shared<core::Session>(model.data(), model.size(), sessionOptions);
      }

      auto loaded = std::make_shared<Loaded>();
      loaded->session = std::make_shared<ns::CoreBackedSession>(std::move(session));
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

      const ModelInput shape = readModelInput(*input, declared.input);
      loaded->input.height = shape.height;
      loaded->input.width = shape.width;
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
        std::lock_guard<std::mutex> guard(stateMutex_);
        if (generation != loadGeneration_) {
          throw reject("load superseded by a newer request");
        }
        loaded_ = std::move(loaded);
        state_ = DetectorState::READY;
      }
    } catch (...) {
      std::lock_guard<std::mutex> guard(stateMutex_);
      if (generation == loadGeneration_) {
        state_ = loaded_ != nullptr ? DetectorState::READY : DetectorState::FAILED;
      }
      throw;
    }
  });
}

std::shared_ptr<Promise<std::vector<TextLine>>> OcrObject::recognizeImage(
    const std::shared_ptr<HybridImageSpec>& image, const std::vector<TextRegion>& boxes) {
  if (image == nullptr) {
    return Promise<std::vector<TextLine>>::rejected(
        std::make_exception_ptr(std::invalid_argument("recognizeImage: image is null")));
  }
  const auto concrete = std::dynamic_pointer_cast<ImageObject>(image);
  if (concrete == nullptr) {
    return Promise<std::vector<TextLine>>::rejected(std::make_exception_ptr(
        reject("recognizeImage: image was not created by this module")));
  }

  std::shared_ptr<Loaded> loaded;
  {
    std::lock_guard<std::mutex> guard(stateMutex_);
    if (state_ != DetectorState::READY || loaded_ == nullptr) {
      return Promise<std::vector<TextLine>>::rejected(std::make_exception_ptr(
          reject("ocr is not ready; call loadFromFile/loadFromBytes first")));
    }
    loaded = loaded_;
  }

  // Validate once on the JS thread: NaN or an inverted box is a caller error and
  // should reject before a worker starts decoding anything.
  for (const TextRegion& box : boxes) {
    if (!std::isfinite(box.x0) || !std::isfinite(box.y0) || !std::isfinite(box.x1) ||
        !std::isfinite(box.y1) || !(box.x1 > box.x0) || !(box.y1 > box.y0)) {
      return Promise<std::vector<TextLine>>::rejected(std::make_exception_ptr(
          reject("boxes must be finite, non-empty source-pixel rectangles")));
    }
  }

  const std::shared_ptr<nv::NativeImage> native = concrete->nativeImage();
  return Promise<std::vector<TextLine>>::async(
      [loaded, native, boxes, this]() { return recognize(loaded, native, boxes); });
}

std::vector<TextLine> OcrObject::recognize(
    const std::shared_ptr<Loaded>& loaded, const std::shared_ptr<nv::NativeImage>& image,
    const std::vector<TextRegion>& boxes) {
  if (boxes.empty()) {
    return {};
  }
  const nv::ImageView& view = image->view();
  std::vector<TextLine> lines;
  lines.reserve(boxes.size());

  for (const TextRegion& input : boxes) {
    const TextRegion box = clippedRegion(input, view.width, view.height);
    if (!(box.x1 > box.x0) || !(box.y1 > box.y0)) {
      throw reject("a box lies entirely outside the image");
    }

    const float boxWidth = static_cast<float>(box.x1 - box.x0);
    const float boxHeight = static_cast<float>(box.y1 - box.y0);
    // PaddleOCR feeds one line at a time and derives the width from the aspect
    // ratio, with 320 as the minimum. A fixed-width model ignores this and
    // stretches the crop instead.
    std::int32_t width = loaded->input.width;
    if (width == 0) {
      width = static_cast<std::int32_t>(static_cast<float>(loaded->input.height) *
                                        (boxWidth / boxHeight));
      width = std::max(width, 320);
    }

    nv::PreprocessOptions options;
    options.outputWidth = width;
    options.outputHeight = loaded->input.height;
    options.layout = loaded->input.layout;
    options.outputFormat = nv::PixelFormat::RGB888;
    options.resizeMode = nv::ResizeMode::Stretch;
    options.interpolation = nv::Interpolation::Bilinear;
    options.normalize = loaded->input.normalize;
    options.crop = nv::BoxF{.x0 = static_cast<float>(box.x0),
                            .y0 = static_cast<float>(box.y0),
                            .x1 = static_cast<float>(box.x1),
                            .y1 = static_cast<float>(box.y1)};

    nv::PreprocessPlan plan = nv::PreprocessPlan::compile(view, options);
    auto pipeline = nv::nativePipeline(plan);
    const nv::ImageOutputSpec& output = pipeline->output();
    nv::TensorBuffer scratch = nv::TensorBuffer::alloc(output.shape, output.dtype);

    ni::NativeRunOnImageOptions run;
    run.inputName = loaded->inputName;
    if (!loaded->outputName.empty()) {
      run.outputNames = {loaded->outputName};
    }

    auto result = ni::runOnImage(*pipeline, *image, scratch, *loaded->session, run);
    if (const core::NativeError* error = std::get_if<core::NativeError>(&result)) {
      throw reject(error->message);
    }
    const std::vector<core::Tensor>& outputs = std::get<std::vector<core::Tensor>>(result);
    if (outputs.empty()) {
      throw reject("recognition model produced no output");
    }
    const core::Tensor& tensor = outputs.front();
    core::TensorView tensorView;
    tensorView.data = tensor.data();
    tensorView.bytes = tensor.byteSize();
    tensorView.shape = tensor.shape();
    tensorView.dtype = tensor.dtype();

    const models::Recognition decoded = models::decodeCtc(
        tensorView, loaded->charset,
        models::RecognitionOptions{.blankIndex = loaded->blankIndex, .softmax = loaded->softmax});

    TextLine line;
    line.text = decoded.text;
    line.score = static_cast<double>(decoded.score);
    line.box = input;
    lines.push_back(std::move(line));
  }
  return lines;
}

}  // namespace margelo::nitro::onnx::vision
