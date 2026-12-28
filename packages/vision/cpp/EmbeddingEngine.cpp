#include "EmbeddingEngine.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "VisionConversions.hpp"

#include "nitro_onnx/core/session.hpp"
#include "nitro_onnx/session/serialized_session.hpp"
#include "nitro_onnx/core/tensor.hpp"
#include "nitro_onnx/vision/tensor_buffer.hpp"

namespace margelo::nitro::onnx::vision {

namespace core = nitro_onnx::core;
namespace nv = nitro_onnx::vision;
namespace ns = nitro_onnx::session;

namespace {

std::runtime_error reject(std::string message) {
  return std::runtime_error(std::move(message));
}

std::int32_t positiveExtent(double value, const char* name) {
  if (!std::isfinite(value) || value <= 0.0 ||
      value > static_cast<double>(std::numeric_limits<std::int32_t>::max()) ||
      value != std::trunc(value)) {
    throw std::invalid_argument(std::string(name) + " must be a positive integer");
  }
  return static_cast<std::int32_t>(value);
}

std::size_t shapeProduct(const std::vector<std::int64_t>& shape, const char* what) {
  std::size_t product = 1;
  for (std::int64_t extent : shape) {
    if (extent <= 0) {
      throw reject(std::string(what) + " declares a dynamic or empty extent");
    }
    if (product > SIZE_MAX / static_cast<std::size_t>(extent)) {
      throw reject(std::string(what) + " shape is too large");
    }
    product *= static_cast<std::size_t>(extent);
  }
  return product;
}

const core::TensorInfo* findByName(const std::vector<core::TensorInfo>& list,
                                   const std::string& name) {
  for (const core::TensorInfo& info : list) {
    if (name.empty() || info.name == name) {
      return &info;
    }
  }
  return nullptr;
}

}  // namespace

nv::PreprocessOptions embeddingPreprocess(const core::TensorInfo& input,
                                          const std::optional<DetectorInput>& config,
                                          std::int32_t fallbackExtent) {
  if (input.shape.size() != 4) {
    throw reject("model input '" + input.name + "' is not a 4-D image tensor");
  }
  const auto validChannels = [](std::int64_t value) { return value >= 1 && value <= 4; };
  nv::TensorLayout layout = nv::TensorLayout::NCHW;
  std::int64_t expectedWidth = 0;
  std::int64_t expectedHeight = 0;
  std::int64_t modelChannels = 0;
  if (validChannels(input.shape[1])) {
    modelChannels = input.shape[1];
    expectedWidth = input.shape[3];
    expectedHeight = input.shape[2];
  } else if (validChannels(input.shape[3])) {
    layout = nv::TensorLayout::NHWC;
    modelChannels = input.shape[3];
    expectedWidth = input.shape[2];
    expectedHeight = input.shape[1];
  } else {
    throw reject("model input '" + input.name + "' has no identifiable channel axis");
  }

  if (config.has_value() && config->layout.has_value()) {
    layout = toNativeLayout(*config->layout);
    const std::int64_t channelAxis = layout == nv::TensorLayout::NCHW
                                         ? input.shape[1]
                                         : input.shape[3];
    if (!validChannels(channelAxis)) {
      throw reject("input layout disagrees with model input '" + input.name + "'");
    }
    modelChannels = channelAxis;
    expectedWidth = layout == nv::TensorLayout::NCHW ? input.shape[3] : input.shape[2];
    expectedHeight = layout == nv::TensorLayout::NCHW ? input.shape[2] : input.shape[1];
  }

  // The fused preprocess writes one channel per source component, so the
  // configured pixel format has to match the model's channel count. Two-channel
  // image inputs have no PixelFormat equivalent and are rejected here rather
  // than failing in ORT on the first frame.
  nv::PixelFormat defaultFormat = nv::PixelFormat::Unknown;
  switch (modelChannels) {
    case 1:
      defaultFormat = nv::PixelFormat::Gray8;
      break;
    case 3:
      defaultFormat = nv::PixelFormat::RGB888;
      break;
    case 4:
      defaultFormat = nv::PixelFormat::RGBA8888;
      break;
    default:
      throw reject("model input '" + input.name + "' declares " +
                   std::to_string(modelChannels) +
                   " channels; embedding inputs support 1, 3 or 4");
  }

  // 0 and -1 mean dynamic; any other negative extent is a corrupt shape and has
  // to fail here, not be silently resized to the fallback on the first run.
  const std::int64_t extents[2] = {expectedWidth, expectedHeight};
  for (std::int64_t extent : extents) {
    if (extent < 0 && extent != -1) {
      throw reject("model input '" + input.name + "' declares an invalid extent " +
                   std::to_string(extent));
    }
  }

  nv::PreprocessOptions options;
  options.layout = layout;
  options.outputWidth = expectedWidth >= 0 ? static_cast<std::int32_t>(expectedWidth)
                                            : fallbackExtent;
  options.outputHeight = expectedHeight >= 0 ? static_cast<std::int32_t>(expectedHeight)
                                              : fallbackExtent;
  options.resizeMode = nv::ResizeMode::Stretch;
  options.padValue = 0;
  options.outputFormat = defaultFormat;
  options.normalize.scale = 1.0f / 255.0f;

  if (config.has_value()) {
    const std::int32_t width = positiveExtent(config->width, "input.width");
    const std::int32_t height = positiveExtent(config->height, "input.height");
    if ((expectedWidth >= 0 && width != expectedWidth) ||
        (expectedHeight >= 0 && height != expectedHeight)) {
      throw reject("input size " + std::to_string(width) + "x" + std::to_string(height) +
                   " disagrees with model input '" + input.name + "'");
    }
    options.outputWidth = width;
    options.outputHeight = height;
    if (config->format.has_value()) {
      options.outputFormat = toNativePixelFormat(*config->format);
      const std::uint8_t configured = nv::describe(options.outputFormat).channels;
      if (configured != static_cast<std::uint8_t>(modelChannels)) {
        throw reject("input format '" + std::string(nv::toString(options.outputFormat)) +
                     "' has " + std::to_string(configured) + " channels but model input '" +
                     input.name + "' declares " + std::to_string(modelChannels));
      }
    }
    if (config->resizeMode.has_value()) {
      options.resizeMode = toNativeResizeMode(*config->resizeMode);
    }
    if (config->interpolation.has_value()) {
      options.interpolation = toNativeInterpolation(*config->interpolation);
    }
    if (config->crop.has_value()) {
      const CropBox& crop = *config->crop;
      options.crop = nv::BoxF{.x0 = static_cast<float>(crop.x),
                             .y0 = static_cast<float>(crop.y),
                             .x1 = static_cast<float>(crop.x + crop.width),
                             .y1 = static_cast<float>(crop.y + crop.height)};
    }
    if (config->colorMatrix.has_value()) {
      nv::YuvMatrix matrix;
      matrix.space = config->colorMatrix->space == ColorSpace::BT709 ? nv::ColorSpace::BT709
                                                                    : nv::ColorSpace::BT601;
      matrix.range = config->colorMatrix->range == ColorRange::FULL ? nv::ColorRange::Full
                                                                  : nv::ColorRange::Limited;
      options.colorMatrix = matrix;
    }
    if (config->alphaAssociation.has_value()) {
      options.alphaAssociation = toNativeAlphaAssociation(*config->alphaAssociation);
    }
    if (config->alphaMode.has_value()) {
      options.alphaMode = toNativeAlphaMode(*config->alphaMode);
    }
    if (config->normalize.has_value()) {
      const NormalizeConfig& normalize = *config->normalize;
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
    if (config->padValue.has_value()) {
      if (!std::isfinite(*config->padValue) || *config->padValue < 0.0 ||
          *config->padValue > 255.0 || *config->padValue != std::trunc(*config->padValue)) {
        throw std::invalid_argument("input.padValue must be an integer within [0, 255]");
      }
      options.padValue = static_cast<std::int32_t>(*config->padValue);
    }
  }

  if (options.outputWidth <= 0 || options.outputHeight <= 0) {
    throw reject("model input '" + input.name + "' has no usable spatial extent");
  }
  return options;
}

EmbeddingEngine::EmbeddingEngine(std::shared_ptr<ns::NativeSession> session, Options options,
                                 std::int32_t dimensions)
    : session_(std::move(session)), options_(std::move(options)), dimensions_(dimensions) {}

std::shared_ptr<EmbeddingEngine> EmbeddingEngine::load(
    std::vector<std::uint8_t> model, const core::SessionOptions& sessionOptions, Options options) {
  if (model.empty()) {
    throw reject("embedding model is empty");
  }
  auto coreSession = std::make_shared<core::Session>(model.data(), model.size(), sessionOptions);
  auto native = ns::serializedSession(ns::coreBackedSession(std::move(coreSession)));

  const std::vector<core::TensorInfo>& inputs = native->inputs();
  if (inputs.size() != 1) {
    throw reject("an embedding model must declare exactly one input");
  }
  const core::TensorInfo* input = findByName(inputs, options.inputName);
  if (input == nullptr) {
    throw reject("model has no input named '" + options.inputName + "'");
  }
  // PreprocessPlan::applyToTensor writes Float32 only. Accepting Uint8 or Int32
  // here would pass load and fail at the first session.run with a dtype
  // mismatch, so keep the surface honest until a conversion pass exists.
  if (input->dtype != core::DType::Float32) {
    throw reject("embedding image input '" + input->name + "' must be float32");
  }
  options.inputName = input->name;
  if (options.maxBatchSize <= 0) {
    throw reject("maxBatchSize must be positive");
  }
  // Fixed batches (1, 2, 4, ...) are deliberately not batched: a fixed N
  // model cannot accept a partial chunk or an arbitrary count, and padding one
  // only to discard outputs hides the contract. Batch is dynamic-batch only.
  const std::int64_t declaredBatch = input->shape.empty() ? 1 : input->shape[0];
  const bool batchSupported = declaredBatch == -1;
  options.preprocess = embeddingPreprocess(*input, options.input, 224);
  if (options.faceNormalize && !(options.input.has_value() && options.input->normalize.has_value())) {
    options.preprocess.normalize.scale = 1.0f / 255.0f;
    options.preprocess.normalize.meanNormalized = {0.5f, 0.5f, 0.5f};
    options.preprocess.normalize.stdNormalized = {0.5f, 0.5f, 0.5f};
  }

  const std::vector<core::TensorInfo>& outputs = native->outputs();
  if (outputs.empty()) {
    throw reject("model declares no outputs");
  }
  const core::TensorInfo* output = findByName(outputs, options.outputName);
  if (output == nullptr) {
    throw reject("model has no output named '" + options.outputName + "'");
  }
  options.outputName = output->name;

  auto engine = std::shared_ptr<EmbeddingEngine>(
      new EmbeddingEngine(std::move(native), std::move(options), 0));
  engine->batchSupported_ = batchSupported;
  engine->dimensions_ = engine->resolveDimensions();
  if (engine->dimensions_ <= 0) {
    throw reject("could not determine the embedding dimension");
  }
  return engine;
}

std::int32_t EmbeddingEngine::resolveDimensions() const {
  const core::TensorInfo* output = findByName(session_->outputs(), options_.outputName);
  if (output == nullptr || output->dtype != core::DType::Float32) {
    throw reject("embedding output must be float32");
  }
  const std::vector<std::int64_t>& shape = output->shape;
  const auto channel = [this, &shape]() -> std::int64_t {
    switch (options_.pooling) {
      case EmbeddingPooling::NONE:
        return -1;
      case EmbeddingPooling::MEAN:
      case EmbeddingPooling::CLS:
        if (shape.size() == 4) {
          return options_.outputLayout == nv::TensorLayout::NCHW ? shape[1] : shape[3];
        }
        if (shape.size() == 3) {
          return shape[2];
        }
        if (shape.size() == 2) {
          return shape[1];
        }
        if (shape.size() == 1) {
          return shape[0];
        }
        return -1;
    }
    return -1;
  };

  const std::int64_t inferred = channel();
  if (inferred > 0) {
    const std::int32_t value = static_cast<std::int32_t>(inferred);
    if (options_.dimensions > 0 && options_.dimensions != value) {
      throw reject("configured dimensions " + std::to_string(options_.dimensions) +
                   " disagree with the model output dimension " + std::to_string(value));
    }
    return value;
  }
  if (options_.dimensions > 0) {
    return options_.dimensions;
  }
  // "none" can still infer from a fully static shape; a dynamic axis needs an
  // explicit dimension, because guessing one would silently accept garbage.
  try {
    const std::size_t total = shapeProduct(shape, "embedding output");
    if (total > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
      throw reject("embedding dimension is too large");
    }
    return static_cast<std::int32_t>(total);
  } catch (const std::exception&) {
    throw reject("embedding output shape is not static; set output.dimensions");
  }
}

std::vector<std::vector<float>> EmbeddingEngine::reduce(const core::Tensor& tensor,
                                                        std::size_t expectedCount) const {
  if (tensor.dtype() != core::DType::Float32) {
    throw reject("embedding output is not float32");
  }
  const std::vector<std::int64_t>& shape = tensor.shape();
  const float* data = static_cast<const float*>(tensor.data());
  if (data == nullptr || shape.empty()) {
    throw reject("embedding output is empty");
  }
  const std::size_t total = shapeProduct(shape, "embedding output");
  if (tensor.byteSize() != total * sizeof(float)) {
    throw reject("embedding output byte size disagrees with its shape");
  }

  const std::size_t declaredBatch =
      shape.size() == 1 ? 1 : static_cast<std::size_t>(shape[0]);
  if (declaredBatch != expectedCount) {
    throw reject("embedding output batch " + std::to_string(declaredBatch) +
                 " does not match " + std::to_string(expectedCount) + " inputs");
  }
  std::vector<std::int64_t> sampleShape(shape.begin() + (shape.size() == 1 ? 0 : 1), shape.end());
  const std::size_t sampleTotal = shapeProduct(sampleShape, "embedding output sample");

  std::vector<std::vector<float>> results;
  results.reserve(expectedCount);
  for (std::size_t item = 0; item < expectedCount; ++item) {
    const float* sample = data + item * sampleTotal;
    std::vector<float> values;
    switch (options_.pooling) {
      case EmbeddingPooling::NONE: {
        values.assign(sample, sample + sampleTotal);
        break;
      }
      case EmbeddingPooling::MEAN: {
        if (sampleShape.size() == 1) {
          values.assign(sample, sample + sampleTotal);
        } else if (sampleShape.size() == 2) {
          const std::size_t tokens = static_cast<std::size_t>(sampleShape[0]);
          const std::size_t channels = static_cast<std::size_t>(sampleShape[1]);
          values.assign(channels, 0.0f);
          for (std::size_t token = 0; token < tokens; ++token) {
            for (std::size_t c = 0; c < channels; ++c) {
              values[c] += sample[token * channels + c];
            }
          }
          for (float& value : values) {
            value /= static_cast<float>(tokens);
          }
        } else if (sampleShape.size() == 3) {
          const std::size_t channels = static_cast<std::size_t>(
              options_.outputLayout == nv::TensorLayout::NCHW ? sampleShape[0] : sampleShape[2]);
          const std::size_t height = static_cast<std::size_t>(
              options_.outputLayout == nv::TensorLayout::NCHW ? sampleShape[1] : sampleShape[0]);
          const std::size_t width = static_cast<std::size_t>(
              options_.outputLayout == nv::TensorLayout::NCHW ? sampleShape[2] : sampleShape[1]);
          values.assign(channels, 0.0f);
          for (std::size_t y = 0; y < height; ++y) {
            for (std::size_t x = 0; x < width; ++x) {
              for (std::size_t c = 0; c < channels; ++c) {
                const std::size_t index = options_.outputLayout == nv::TensorLayout::NCHW
                                              ? c * height * width + y * width + x
                                              : (y * width + x) * channels + c;
                values[c] += sample[index];
              }
            }
          }
          const float count = static_cast<float>(height * width);
          for (float& value : values) {
            value /= count;
          }
        } else {
          throw reject("mean pooling does not support this embedding output rank");
        }
        break;
      }
      case EmbeddingPooling::CLS: {
        if (sampleShape.size() == 1) {
          values.assign(sample, sample + sampleTotal);
        } else if (sampleShape.size() == 2) {
          values.assign(sample, sample + static_cast<std::size_t>(sampleShape[1]));
        } else {
          throw reject("cls pooling expects [N, tokens, channels]");
        }
        break;
      }
    }

    if (values.empty()) {
      throw reject("embedding output has no dimensions");
    }
    if (values.size() != static_cast<std::size_t>(dimensions_)) {
      throw reject("embedding output has " + std::to_string(values.size()) +
                   " dimensions, expected " + std::to_string(dimensions_));
    }
    for (float value : values) {
      if (!std::isfinite(value)) {
        throw reject("embedding output contains NaN or infinity");
      }
    }
    if (options_.normalize) {
      double sum = 0.0;
      for (float value : values) {
        sum += static_cast<double>(value) * value;
      }
      const double norm = std::sqrt(sum);
      if (!(norm > 1e-12)) {
        throw reject("embedding output has zero norm and cannot be normalized");
      }
      for (float& value : values) {
        value = static_cast<float>(static_cast<double>(value) / norm);
      }
    }
    results.push_back(std::move(values));
  }
  return results;
}

std::vector<float> EmbeddingEngine::embed(const nv::NativeImage& image) {
  const nv::ImageView& view = image.view();

  nv::PreprocessPlan plan;
  {
    std::lock_guard<std::mutex> guard(compileMutex_);
    if (!plan_.valid() || !sourceKnown_ || sourceWidth_ != view.width ||
        sourceHeight_ != view.height || sourceFormat_ != view.format) {
      plan_ = nv::PreprocessPlan::compile(view, options_.preprocess);
      sourceKnown_ = true;
      sourceWidth_ = view.width;
      sourceHeight_ = view.height;
      sourceFormat_ = view.format;
    }
    plan = plan_;
  }

  nv::TensorBuffer scratch = plan.applyToTensor(view);
  const core::TensorView tensor{scratch.data(), scratch.byteSize(), scratch.shape(),
                                scratch.dtype()};
  const auto result = session_->run({options_.inputName}, {tensor}, {options_.outputName});
  if (const core::NativeError* error = std::get_if<core::NativeError>(&result)) {
    throw reject(error->message);
  }
  const std::vector<core::Tensor>& outputs = std::get<std::vector<core::Tensor>>(result);
  if (outputs.empty()) {
    throw reject("session returned no embedding output");
  }
  return reduce(outputs.front(), 1).front();
}

std::vector<float> EmbeddingEngine::embedFrame(const nv::FrameInfo& frame) {
  auto oriented = nv::orientFrame(frame);
  const nv::PreprocessOptions options =
      nv::framePreprocessOptions(frame, options_.preprocess);
  nv::PreprocessPlan plan = nv::PreprocessPlan::compile(oriented.view, options);
  nv::TensorBuffer scratch = plan.applyToTensor(oriented.view);
  const core::TensorView tensor{scratch.data(), scratch.byteSize(), scratch.shape(),
                                scratch.dtype()};
  const auto result = session_->run({options_.inputName}, {tensor}, {options_.outputName});
  if (const core::NativeError* error = std::get_if<core::NativeError>(&result)) {
    throw reject(error->message);
  }
  const std::vector<core::Tensor>& outputs = std::get<std::vector<core::Tensor>>(result);
  if (outputs.empty()) {
    throw reject("session returned no embedding output");
  }
  return reduce(outputs.front(), 1).front();
}

std::vector<std::vector<float>> EmbeddingEngine::embedBatch(
    const std::vector<std::shared_ptr<nv::NativeImage>>& images) {
  if (images.empty()) {
    return {};
  }
  if (!batchSupported_) {
    throw reject("embedding model does not accept batch input");
  }
  if (images.size() == 1) {
    return {embed(*images.front())};
  }

  std::vector<std::vector<float>> results;
  results.reserve(images.size());
  const std::size_t limit = static_cast<std::size_t>(options_.maxBatchSize);
  for (std::size_t offset = 0; offset < images.size(); offset += limit) {
    const std::size_t count = std::min(limit, images.size() - offset);

    // Compile against the first source in the chunk, then hold the plan for
    // every sample. A batch has one shape, so a source that disagrees is a
    // caller error rather than something to resize per item.
    nv::PreprocessPlan plan;
    {
      std::lock_guard<std::mutex> guard(compileMutex_);
      const nv::ImageView& first = images[offset]->view();
      if (!plan_.valid() || !sourceKnown_ || sourceWidth_ != first.width ||
          sourceHeight_ != first.height || sourceFormat_ != first.format) {
        plan_ = nv::PreprocessPlan::compile(first, options_.preprocess);
        sourceKnown_ = true;
        sourceWidth_ = first.width;
        sourceHeight_ = first.height;
        sourceFormat_ = first.format;
      }
      plan = plan_;
    }

    std::vector<std::int64_t> batchShape = plan.output().shape;
    batchShape[0] = static_cast<std::int64_t>(count);
    nv::TensorBuffer scratch = nv::TensorBuffer::alloc(batchShape, core::DType::Float32);
    const std::size_t sampleBytes = plan.output().byteSize;
    const nv::ImageView firstView = images[offset]->view();

    for (std::size_t i = 0; i < count; ++i) {
      const nv::ImageView& view = images[offset + i]->view();
      if (view.width != firstView.width || view.height != firstView.height ||
          view.format != firstView.format) {
        throw reject("batch sample " + std::to_string(i) +
                     " disagrees with the first sample's geometry");
      }
      nv::TensorBuffer one = plan.applyToTensor(view);
      std::memcpy(static_cast<std::uint8_t*>(scratch.mutableData()) + i * sampleBytes,
                  one.data(), sampleBytes);
    }

    const core::TensorView tensor{scratch.data(), scratch.byteSize(), scratch.shape(),
                                  scratch.dtype()};
    const auto result = session_->run({options_.inputName}, {tensor}, {options_.outputName});
    if (const core::NativeError* error = std::get_if<core::NativeError>(&result)) {
      throw reject(error->message);
    }
    const std::vector<core::Tensor>& outputs = std::get<std::vector<core::Tensor>>(result);
    if (outputs.empty()) {
      throw reject("session returned no embedding output");
    }
    auto chunk = reduce(outputs.front(), count);
    for (auto& values : chunk) {
      results.push_back(std::move(values));
    }
  }
  return results;
}

std::vector<::nitro_onnx::core::ExecutionEvidence> EmbeddingEngine::executionEvidence() const {
  if (!session_) return {};
  session_->finishProfiling();
  return session_->executionEvidence();
}

}  // namespace margelo::nitro::onnx::vision
