#include "FaceRecognizerObject.hpp"

#include <NitroModules/ArrayBuffer.hpp>
#include <NitroModules/Promise.hpp>

#include "error_wire.hpp"
#include "EvidenceWire.hpp"

#include <algorithm>
#include <array>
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

#include <cstdio>
#include <string>
#include "nitro_onnx/models/face.hpp"
#include "nitro_onnx/vision/image_buffer.hpp"
#include "nitro_onnx/vision/pixel_format.hpp"
#include "internal/yuv.hpp"
#include "SessionOptions.hpp"
#include "VisionConversions.hpp"
#include "VisionDecode.hpp"

#include "nitro_onnx/vision/face_align.hpp"

namespace margelo::nitro::onnx::vision {

namespace core = nitro_onnx::core;
namespace nv = nitro_onnx::vision;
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

EmbeddingEngine::Options toOptions(const std::optional<FaceRecognizerConfig>& config) {
  EmbeddingEngine::Options options;
  options.faceNormalize = true;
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


std::array<nv::PointF, 5> pointsFromBoxF(const nv::BoxF& box) {
  const double left = box.x0;
  const double top = box.y0;
  const double width = static_cast<double>(box.x1) - left;
  const double height = static_cast<double>(box.y1) - top;
  if (!std::isfinite(left) || !std::isfinite(top) || !std::isfinite(width) ||
      !std::isfinite(height) || width <= 0.0 || height <= 0.0) {
    throw std::invalid_argument("face box must have finite coordinates and positive extents");
  }
  // Canonical proportions inside a face box, used only when the caller has no
  // five landmarks. This still removes the aspect mismatch, but it cannot undo
  // in-plane rotation the way real landmarks do.
  return {{
      {static_cast<float>(left + width * 0.35), static_cast<float>(top + height * 0.38)},
      {static_cast<float>(left + width * 0.65), static_cast<float>(top + height * 0.38)},
      {static_cast<float>(left + width * 0.50), static_cast<float>(top + height * 0.55)},
      {static_cast<float>(left + width * 0.38), static_cast<float>(top + height * 0.78)},
      {static_cast<float>(left + width * 0.62), static_cast<float>(top + height * 0.78)},
  }};
}

std::array<nv::PointF, 5> pointsFromBox(const Box& box) {
  return pointsFromBoxF(nv::BoxF{static_cast<float>(box.x), static_cast<float>(box.y),
                                 static_cast<float>(box.x + box.width),
                                 static_cast<float>(box.y + box.height)});
}

std::array<nv::PointF, 5> requireLandmarks(const FaceRegion& region) {
  if (region.landmarks.has_value() && region.landmarks->size() == 5) {
    std::array<nv::PointF, 5> points{};
    for (std::size_t i = 0; i < 5; ++i) {
      const Point& point = (*region.landmarks)[i];
      if (!std::isfinite(point.x) || !std::isfinite(point.y)) {
        throw std::invalid_argument("face landmark is non-finite");
      }
      points[i] = {static_cast<float>(point.x), static_cast<float>(point.y)};
    }
    return points;
  }
  if (region.box.has_value()) {
    return pointsFromBox(*region.box);
  }
  throw std::invalid_argument("face needs five landmarks or a box");
}

}  // namespace

FaceRecognizerObject::FaceRecognizerObject() : HybridObject(TAG) {}

std::shared_ptr<Promise<void>> FaceRecognizerObject::loadFromFile(
    const std::string& path, const std::optional<FaceRecognizerConfig>& config) {
  if (path.empty()) {
    return wire::rejectedNormalized<void>(
        std::make_exception_ptr(std::invalid_argument("loadFromFile: path is empty")));
  }
  return load({}, path, config);
}

std::shared_ptr<Promise<void>> FaceRecognizerObject::loadFromBytes(
    const std::shared_ptr<ArrayBuffer>& bytes, const std::optional<FaceRecognizerConfig>& config) {
  if (bytes == nullptr || bytes->size() == 0) {
    return wire::rejectedNormalized<void>(
        std::make_exception_ptr(std::invalid_argument("loadFromBytes: bytes are empty")));
  }
  std::vector<std::uint8_t> staged(bytes->size());
  std::memcpy(staged.data(), bytes->data(), staged.size());
  return load(std::move(staged), {}, config);
}

std::shared_ptr<Promise<void>> FaceRecognizerObject::load(
    std::vector<std::uint8_t> bytes, std::string path,
    const std::optional<FaceRecognizerConfig>& config) {
  const auto state = state_;
  EmbeddingEngine::Options options;
  core::SessionOptions sessionOptions;
  try {
    options = toOptions(config);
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

void FaceRecognizerObject::unload() {
  std::lock_guard<std::mutex> guard(state_->mutex);
  ++state_->generation;
  state_->engine.reset();
  state_->state = DetectorState::IDLE;
}

std::vector<ExecutionEvidence> FaceRecognizerObject::executionEvidence() {
  std::lock_guard<std::mutex> guard(state_->mutex);
  if (state_->state != DetectorState::READY || state_->engine == nullptr) {
    return {};
  }
  return toSpecEvidence(state_->engine->executionEvidence());
}

DetectorState FaceRecognizerObject::getState() {
  std::lock_guard<std::mutex> guard(state_->mutex);
  return state_->state;
}

double FaceRecognizerObject::getDimensions() {
  std::lock_guard<std::mutex> guard(state_->mutex);
  return state_->engine == nullptr ? 0.0 : state_->engine->dimensions();
}

Embedding FaceRecognizerObject::toJs(const std::vector<float>& values) {
  std::shared_ptr<ArrayBuffer> buffer =
      ArrayBuffer::copy(reinterpret_cast<const std::uint8_t*>(values.data()),
                        values.size() * sizeof(float));
  return Embedding{static_cast<double>(values.size()), std::move(buffer)};
}

std::shared_ptr<Promise<std::vector<Embedding>>> FaceRecognizerObject::recognizeImage(
    const std::shared_ptr<HybridImageSpec>& image, const std::vector<FaceRegion>& faces) {
  try {
    requireImage(image, "recognizeImage");
  } catch (const std::exception& error) {
    return wire::rejectedNormalized<std::vector<Embedding>>(std::current_exception());
  }
  return recognize({}, {}, image, faces);
}

std::shared_ptr<Promise<std::vector<Embedding>>> FaceRecognizerObject::recognizeFromFile(
    const std::string& path, const std::vector<FaceRegion>& faces) {
  if (path.empty()) {
    return wire::rejectedNormalized<std::vector<Embedding>>(
        std::make_exception_ptr(std::invalid_argument("recognizeFromFile: path is empty")));
  }
  return recognize({}, path, nullptr, faces);
}

std::shared_ptr<Promise<std::vector<Embedding>>> FaceRecognizerObject::recognizeFromBytes(
    const std::shared_ptr<ArrayBuffer>& bytes, const std::vector<FaceRegion>& faces) {
  if (bytes == nullptr || bytes->size() == 0) {
    return wire::rejectedNormalized<std::vector<Embedding>>(
        std::make_exception_ptr(std::invalid_argument("recognizeFromBytes: bytes are empty")));
  }
  std::vector<std::uint8_t> staged(bytes->size());
  std::memcpy(staged.data(), bytes->data(), staged.size());
  return recognize(std::move(staged), {}, nullptr, faces);
}

std::shared_ptr<Promise<std::vector<Embedding>>> FaceRecognizerObject::recognize(
    std::vector<std::uint8_t> bytes, std::string path,
    std::shared_ptr<HybridImageSpec> image, std::vector<FaceRegion> faces) {
  std::shared_ptr<EmbeddingEngine> engine;
  {
    std::lock_guard<std::mutex> guard(state_->mutex);
    engine = state_->engine;
  }
  if (engine == nullptr) {
    return wire::rejectedNormalized<std::vector<Embedding>>(std::make_exception_ptr(
        std::runtime_error("FaceRecognizer has not loaded a model")));
  }
  if (faces.empty()) {
    return wire::rejectedNormalized<std::vector<Embedding>>(std::make_exception_ptr(
        std::invalid_argument("recognize: at least one face is required")));
  }

  return wire::asyncWire<std::vector<Embedding>>(
      [bytes = std::move(bytes), path = std::move(path), image = std::move(image),
       faces = std::move(faces), engine = std::move(engine)]() mutable
      -> std::vector<Embedding> {
        std::shared_ptr<ImageObject> concrete;
        if (image != nullptr) {
          concrete = requireImage(image, "recognizeImage");
        } else {
          std::vector<std::uint8_t> data = std::move(bytes);
          if (data.empty()) {
            data = readFile(path);
          }
          concrete = imageFromBytes(data);
        }
        const std::shared_ptr<nv::NativeImage> source = concrete->nativeImage();
        std::vector<Embedding> results;
        results.reserve(faces.size());

        // A model that declares batch >1 runs every face in one call. A fixed
        // batch-1 model keeps the per-face loop so the existing API still works;
        // that loop is compatibility, not batch inference.
        if (engine->supportsBatch() && faces.size() > 1) {
          std::vector<std::shared_ptr<nv::NativeImage>> aligned;
          aligned.reserve(faces.size());
          for (const FaceRegion& region : faces) {
            const std::array<nv::PointF, 5> points = requireLandmarks(region);
            nv::ImageBuffer crop = nv::alignFace(source->view(), points,
                                                       engine->inputWidth(),
                                                       engine->inputHeight());
            auto buffer = std::make_shared<nv::ImageBuffer>(std::move(crop));
            aligned.push_back(nv::nativeImage(buffer));
          }
          for (const std::vector<float>& values : engine->embedBatch(aligned)) {
            results.push_back(toJs(values));
          }
          return results;
        }

        for (const FaceRegion& region : faces) {
          const std::array<nv::PointF, 5> points = requireLandmarks(region);
          nv::ImageBuffer aligned = nv::alignFace(source->view(), points,
                                                       engine->inputWidth(),
                                                       engine->inputHeight());
          auto buffer = std::make_shared<nv::ImageBuffer>(std::move(aligned));
          results.push_back(toJs(engine->embed(*nv::nativeImage(buffer))));
        }
        return results;
      });
}

FaceRecognizerObject::StageBackend::StageBackend(std::shared_ptr<EmbeddingEngine> engine)
    : engine_(std::move(engine)) {}

core::NativeResult<std::vector<models::FaceEmbedding>>
FaceRecognizerObject::StageBackend::recognize(const std::shared_ptr<nv::NativeImage>& image,
                                              const std::vector<ni::FaceTarget>& targets,
                                              const ni::FaceStageOptions& options) {
  if (engine_ == nullptr) {
    return core::NativeError{core::Error::Code::InvalidArgument,
                             "face stage: recogniser is not ready"};
  }
  if (image == nullptr) {
    return core::NativeError{core::Error::Code::InvalidArgument, "face stage: image is null"};
  }

  const std::shared_ptr<EmbeddingEngine> engine = engine_;

  std::vector<models::FaceEmbedding> faces;
  if (targets.empty()) {
    // A frame with no faces is a normal frame. The key still gets written with
    // an empty array, so "ran and found nothing" stays distinguishable from
    // "never ran" without the model being invoked for nothing.
    return faces;
  }

  try {
    // The camera path hands this stage YUV, and a projective crop cannot read a
    // chroma plane: convert once at full resolution and align on the packed copy.
    // The matrix is required rather than defaulted — the frame's own colour
    // metadata is already gone, and a guess shows up as a wrong embedding, not as
    // an error. A decoded image is already packed and pays nothing.
    std::optional<nv::ImageBuffer> converted;
    if (nv::isSubsampled(nv::describe(image->view().format))) {
      if (!options.colorMatrix.has_value()) {
        return core::NativeError{
            core::Error::Code::InvalidArgument,
            "face stage: a subsampled source needs an explicit colorMatrix, "
            "{ space: \"bt601\" | \"bt709\", range: \"limited\" | \"full\" }"};
      }
      converted = nv::ImageBuffer::alloc(image->view().width, image->view().height,
                                         nv::PixelFormat::RGB888);
      nv::internal::convertYuvToRgb(image->view(), *options.colorMatrix,
                                    converted->mutableView());
    }
    const std::shared_ptr<nv::NativeImage> source =
        converted.has_value() ? nv::nativeImage(std::make_shared<nv::ImageBuffer>(std::move(*converted)))
                              : image;

    std::vector<std::array<nv::PointF, 5>> points;
    points.reserve(targets.size());
    for (const ni::FaceTarget& target : targets) {
      // Detector landmarks carry the in-plane rotation; the box estimate cannot.
      points.push_back(target.landmarks.has_value() ? *target.landmarks
                                                    : pointsFromBoxF(target.box));
    }

    if (engine->supportsBatch() && points.size() > 1) {
      std::vector<std::shared_ptr<nv::NativeImage>> aligned;
      aligned.reserve(points.size());
      for (const auto& five : points) {
        nv::ImageBuffer crop =
            nv::alignFace(source->view(), five, engine->inputWidth(), engine->inputHeight());
        aligned.push_back(nv::nativeImage(std::make_shared<nv::ImageBuffer>(std::move(crop))));
      }
      const std::vector<std::vector<float>> vectors = engine->embedBatch(aligned);
      faces.reserve(vectors.size());
      for (std::size_t index = 0; index < vectors.size(); ++index) {
        models::FaceEmbedding face;
        const ni::FaceTarget& target = index < targets.size() ? targets[index] : targets.back();
        face.box = target.box;
        face.score = target.score;
        face.embedding = vectors[index];
        faces.push_back(std::move(face));
      }
      return faces;
    }

    faces.reserve(points.size());
    for (std::size_t index = 0; index < points.size(); ++index) {
      nv::ImageBuffer aligned = nv::alignFace(source->view(), points[index],
                                              engine->inputWidth(), engine->inputHeight());
      auto buffer = std::make_shared<nv::ImageBuffer>(std::move(aligned));
      models::FaceEmbedding face;
      face.box = targets[index].box;
      face.score = targets[index].score;
      face.embedding = engine->embed(*nv::nativeImage(buffer));
      faces.push_back(std::move(face));
    }
    return faces;
  } catch (const std::exception& error) {
    return core::NativeError{core::Error::Code::InternalError, error.what()};
  }
}

double FaceRecognizerObject::getStageHandle() {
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
    stage = std::make_shared<ni::FaceStage>(std::make_shared<StageBackend>(engine));
    stageEngine_ = std::move(engine);
    stageHandle_ = nv::stageHandleOf(stage);
  }
  return static_cast<double>(stageHandle_);
}

}  // namespace margelo::nitro::onnx::vision
