#include "ImageEmbedderObject.hpp"

#include <NitroModules/ArrayBuffer.hpp>
#include <NitroModules/Promise.hpp>

#include "error_wire.hpp"
#include "EvidenceWire.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "ImageObject.hpp"
#include "SessionOptions.hpp"
#include "VisionConversions.hpp"
#include "VisionDecode.hpp"

namespace margelo::nitro::onnx::vision {

namespace core = nitro_onnx::core;
namespace nv = nitro_onnx::vision;
namespace ni = nitro_onnx::integration;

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

std::shared_ptr<ImageObject> requireImage(const std::shared_ptr<HybridImageSpec>& image,
                                          const char* method) {
  if (image == nullptr) {
    throw std::invalid_argument(std::string(method) + ": image is null");
  }
  auto concrete = std::dynamic_pointer_cast<ImageObject>(image);
  if (concrete == nullptr) {
    throw std::invalid_argument(std::string(method) + ": image was not created by this module");
  }
  return concrete;
}

EmbeddingEngine::Options toOptions(const std::optional<EmbedderConfig>& config, bool face) {
  EmbeddingEngine::Options options;
  options.faceNormalize = face;
  if (!config.has_value()) {
    return options;
  }
  options.inputName = config->inputName.value_or(std::string{});
  options.input = config->input;
  if (config->maxBatchSize.has_value()) {
    const double value = *config->maxBatchSize;
    if (!std::isfinite(value) || value <= 0.0 ||
        value > static_cast<double>(std::numeric_limits<std::int32_t>::max()) ||
        value != std::trunc(value)) {
      throw std::invalid_argument("maxBatchSize must be a positive integer");
    }
    options.maxBatchSize = static_cast<std::int32_t>(value);
  }
  const EmbeddingOutputConfig output = config->output.value_or(EmbeddingOutputConfig{});
  options.outputName = output.outputName.value_or(std::string{});
  options.pooling = output.pooling.value_or(EmbeddingPooling::NONE);
  options.outputLayout = output.layout.has_value() ? toNativeLayout(*output.layout)
                                                   : nv::TensorLayout::NCHW;
  options.normalize = output.normalize.value_or(true);
  if (output.dimensions.has_value()) {
    const double value = *output.dimensions;
    if (!std::isfinite(value) || value <= 0.0 ||
        value > static_cast<double>(std::numeric_limits<std::int32_t>::max()) ||
        value != std::trunc(value)) {
      throw std::invalid_argument("output.dimensions must be a positive integer");
    }
    options.dimensions = static_cast<std::int32_t>(value);
  }
  return options;
}

}  // namespace

ImageEmbedderObject::ImageEmbedderObject() : HybridObject(TAG) {}

std::shared_ptr<Promise<void>> ImageEmbedderObject::loadFromFile(
    const std::string& path, const std::optional<EmbedderConfig>& config) {
  if (path.empty()) {
    return wire::rejectedNormalized<void>(
        std::make_exception_ptr(std::invalid_argument("loadFromFile: path is empty")));
  }
  return load({}, path, config);
}

std::shared_ptr<Promise<void>> ImageEmbedderObject::loadFromBytes(
    const std::shared_ptr<ArrayBuffer>& bytes, const std::optional<EmbedderConfig>& config) {
  if (bytes == nullptr || bytes->size() == 0) {
    return wire::rejectedNormalized<void>(
        std::make_exception_ptr(std::invalid_argument("loadFromBytes: bytes are empty")));
  }
  std::vector<std::uint8_t> staged(bytes->size());
  std::memcpy(staged.data(), bytes->data(), staged.size());
  return load(std::move(staged), {}, config);
}

std::shared_ptr<Promise<void>> ImageEmbedderObject::load(
    std::vector<std::uint8_t> bytes, std::string path,
    const std::optional<EmbedderConfig>& config) {
  const auto state = state_;
  EmbeddingEngine::Options options;
  core::SessionOptions sessionOptions;
  try {
    options = toOptions(config, false);
    sessionOptions = toCoreOptions(
        config.has_value() ? config->session : std::nullopt,
        config.has_value() ? config->provider : std::nullopt);
  } catch (const std::exception& error) {
    return wire::rejectedNormalized<void>(std::current_exception());
  }

  std::uint64_t generation = 0;
  {
    std::lock_guard<std::mutex> guard(state->mutex);
    generation = ++state->generation;
    if (state->engine == nullptr) {
      state->state = DetectorState::LOADING;
    }
  }

  return wire::asyncWireVoid([bytes = std::move(bytes), path = std::move(path),
                               options = std::move(options), sessionOptions, generation,
                               state]() mutable {
    try {
      std::vector<std::uint8_t> model = std::move(bytes);
      if (model.empty()) {
        model = readFile(path);
      }
      auto engine = EmbeddingEngine::load(std::move(model), sessionOptions, options);
      std::lock_guard<std::mutex> guard(state->mutex);
      if (generation != state->generation) {
        throw reject("load superseded by a newer request");
      }
      state->engine = std::move(engine);
      state->state = DetectorState::READY;
    } catch (...) {
      std::lock_guard<std::mutex> guard(state->mutex);
      if (generation == state->generation) {
        state->state = state->engine != nullptr ? DetectorState::READY : DetectorState::FAILED;
      }
      throw;
    }
  });
}

void ImageEmbedderObject::unload() {
  std::lock_guard<std::mutex> guard(state_->mutex);
  ++state_->generation;
  state_->engine.reset();
  state_->state = DetectorState::IDLE;
}

std::vector<ExecutionEvidence> ImageEmbedderObject::executionEvidence() {
  std::lock_guard<std::mutex> guard(state_->mutex);
  if (state_->state != DetectorState::READY || state_->engine == nullptr) {
    return {};
  }
  return toSpecEvidence(state_->engine->executionEvidence());
}

DetectorState ImageEmbedderObject::getState() {
  std::lock_guard<std::mutex> guard(state_->mutex);
  return state_->state;
}

double ImageEmbedderObject::getDimensions() {
  std::lock_guard<std::mutex> guard(state_->mutex);
  return state_->engine == nullptr ? 0.0 : state_->engine->dimensions();
}

Embedding ImageEmbedderObject::toJs(const std::vector<float>& values) {
  std::shared_ptr<ArrayBuffer> buffer =
      ArrayBuffer::copy(reinterpret_cast<const std::uint8_t*>(values.data()),
                        values.size() * sizeof(float));
  return Embedding{static_cast<double>(values.size()), std::move(buffer)};
}

std::shared_ptr<Promise<Embedding>> ImageEmbedderObject::embedImage(
    const std::shared_ptr<HybridImageSpec>& image) {
  try {
    requireImage(image, "embedImage");
  } catch (const std::exception& error) {
    return wire::rejectedNormalized<Embedding>(std::current_exception());
  }
  return embed({}, {}, image);
}

std::shared_ptr<Promise<std::vector<Embedding>>> ImageEmbedderObject::embedImages(
    const std::vector<std::shared_ptr<HybridImageSpec>>& images) {
  if (images.empty()) {
    return wire::asyncWire<std::vector<Embedding>>([]() { return std::vector<Embedding>{}; });
  }
  try {
    for (const auto& image : images) {
      requireImage(image, "embedImages");
    }
  } catch (const std::exception& error) {
    return wire::rejectedNormalized<std::vector<Embedding>>(std::current_exception());
  }

  std::shared_ptr<EmbeddingEngine> engine;
  {
    std::lock_guard<std::mutex> guard(state_->mutex);
    engine = state_->engine;
  }
  if (engine == nullptr) {
    return wire::rejectedNormalized<std::vector<Embedding>>(std::make_exception_ptr(
        std::runtime_error("ImageEmbedder has not loaded a model")));
  }

  return wire::asyncWire<std::vector<Embedding>>(
      [images = images, engine = std::move(engine)]() mutable -> std::vector<Embedding> {
        std::vector<std::shared_ptr<nv::NativeImage>> native;
        native.reserve(images.size());
        for (const auto& image : images) {
          native.push_back(requireImage(image, "embedImages")->nativeImage());
        }
        auto vectors = engine->embedBatch(native);
        std::vector<Embedding> results;
        results.reserve(vectors.size());
        for (const auto& values : vectors) {
          results.push_back(toJs(values));
        }
        return results;
      });
}

std::shared_ptr<Promise<Embedding>> ImageEmbedderObject::embedFromFile(const std::string& path) {
  if (path.empty()) {
    return wire::rejectedNormalized<Embedding>(
        std::make_exception_ptr(std::invalid_argument("embedFromFile: path is empty")));
  }
  return embed({}, path, nullptr);
}

std::shared_ptr<Promise<Embedding>> ImageEmbedderObject::embedFromBytes(
    const std::shared_ptr<ArrayBuffer>& bytes) {
  if (bytes == nullptr || bytes->size() == 0) {
    return wire::rejectedNormalized<Embedding>(
        std::make_exception_ptr(std::invalid_argument("embedFromBytes: bytes are empty")));
  }
  std::vector<std::uint8_t> staged(bytes->size());
  std::memcpy(staged.data(), bytes->data(), staged.size());
  return embed(std::move(staged), {}, nullptr);
}

std::shared_ptr<Promise<Embedding>> ImageEmbedderObject::embed(
    std::vector<std::uint8_t> bytes, std::string path,
    std::shared_ptr<HybridImageSpec> image) {
  std::shared_ptr<EmbeddingEngine> engine;
  {
    std::lock_guard<std::mutex> guard(state_->mutex);
    engine = state_->engine;
  }
  if (engine == nullptr) {
    return wire::rejectedNormalized<Embedding>(std::make_exception_ptr(
        std::runtime_error("ImageEmbedder has not loaded a model")));
  }

  return wire::asyncWire<Embedding>(
      [bytes = std::move(bytes), path = std::move(path), image = std::move(image),
       engine = std::move(engine)]() mutable -> Embedding {
        std::shared_ptr<ImageObject> concrete;
        if (image != nullptr) {
          concrete = requireImage(image, "embedImage");
        } else {
          std::vector<std::uint8_t> data = std::move(bytes);
          if (data.empty()) {
            data = readFile(path);
          }
          concrete = imageFromBytes(data);
        }
        return toJs(engine->embed(*concrete->nativeImage()));
      });
}

ImageEmbedderObject::StageBackend::StageBackend(std::shared_ptr<EmbeddingEngine> engine)
    : engine_(std::move(engine)) {}

core::NativeResult<std::vector<float>> ImageEmbedderObject::StageBackend::embed(
    const std::shared_ptr<nv::NativeImage>& image) {
  if (engine_ == nullptr) {
    return core::NativeError{core::Error::Code::InvalidArgument,
                             "embedder stage: embedder is not ready"};
  }
  if (image == nullptr) {
    return core::NativeError{core::Error::Code::InvalidArgument, "embedder stage: image is null"};
  }

  const std::shared_ptr<EmbeddingEngine> engine = engine_;

  try {
    // No crop: the model sees the frame. Preprocessing (size, colour order,
    // normalize) is compiled into the engine once per source extent, so a loop
    // of 30 fps frames at a fixed size allocates nothing per call.
    return engine->embed(*image);
  } catch (const std::exception& error) {
    return core::NativeError{core::Error::Code::InternalError, error.what()};
  }
}

double ImageEmbedderObject::getStageHandle() {
  std::shared_ptr<EmbeddingEngine> engine;
  {
    std::lock_guard<std::mutex> guard(state_->mutex);
    engine = state_->engine;
  }
  if (engine == nullptr) {
    return 0.0;
  }

  std::lock_guard<std::mutex> guard(stageMutex);
  if (stageHandle_ == 0 || stageEngine_ != engine) {
    stage = std::make_shared<ni::EmbedderStage>(std::make_shared<StageBackend>(engine));
    stageEngine_ = std::move(engine);
    stageHandle_ = nv::stageHandleOf(stage);
  }
  return static_cast<double>(stageHandle_);
}

}  // namespace margelo::nitro::onnx::vision
