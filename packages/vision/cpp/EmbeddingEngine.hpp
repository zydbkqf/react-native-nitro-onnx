#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "nitrogen/generated/shared/c++/DetectorInput.hpp"
#include "nitrogen/generated/shared/c++/EmbeddingOutputConfig.hpp"
#include "nitrogen/generated/shared/c++/EmbeddingPooling.hpp"

#include "nitro_onnx/core/session_options.hpp"
#include "nitro_onnx/session/native_session.hpp"
#include "nitro_onnx/vision/frame_info.hpp"
#include "nitro_onnx/vision/native_access.hpp"
#include "nitro_onnx/vision/preprocess.hpp"

namespace margelo::nitro::onnx::vision {

// One loaded embedding model. There is no Nitro state here: the two public
// objects (ImageEmbedder, FaceRecognizer) own a shared instance and stay
// responsible for promises and lifecycle.
class EmbeddingEngine {
 public:
  struct Options {
    std::string inputName;
    std::string outputName;
    EmbeddingPooling pooling = EmbeddingPooling::NONE;
    nitro_onnx::vision::TensorLayout outputLayout = nitro_onnx::vision::TensorLayout::NCHW;
    std::int32_t dimensions = 0;
    bool normalize = true;
    // Face models want (x/255 - 0.5) / 0.5 unless the caller said otherwise.
    bool faceNormalize = false;
    // Upper bound for one model run. Larger inputs are split into chunks.
    std::int32_t maxBatchSize = 8;
    std::optional<DetectorInput> input;
    nitro_onnx::vision::PreprocessOptions preprocess;
  };

  static std::shared_ptr<EmbeddingEngine> load(std::vector<std::uint8_t> model,
                                               const nitro_onnx::core::SessionOptions& session,
                                               Options options);

  std::int32_t dimensions() const noexcept { return dimensions_; }
  std::int32_t inputWidth() const noexcept { return options_.preprocess.outputWidth; }
  std::int32_t inputHeight() const noexcept { return options_.preprocess.outputHeight; }

  // Borrows `image` and returns one finite, optionally L2-normalized vector.
  std::vector<float> embed(const nitro_onnx::vision::NativeImage& image);

  // Native-frame entry: applies orientation and per-frame YUV metadata without
  // a JS ArrayBuffer hop, then runs the same embedding model.
  std::vector<float> embedFrame(const nitro_onnx::vision::FrameInfo& frame);

  // True only for a dynamic batch dimension. Fixed batch-1 and fixed batch-N
  // models keep their single-image/loop path because a fixed N cannot accept a
  // partial chunk without padding and result dropping.
  bool supportsBatch() const noexcept { return batchSupported_; }
  std::int32_t maxBatchSize() const noexcept { return options_.maxBatchSize; }

  // Node-level per-EP evidence; finishes profiling first (idempotent).
  std::vector<::nitro_onnx::core::ExecutionEvidence> executionEvidence() const;

  // One run for several images, preserving order. `embed()` is used for a
  // single image, so a non-batch model still supports the existing API.
  std::vector<std::vector<float>> embedBatch(
      const std::vector<std::shared_ptr<nitro_onnx::vision::NativeImage>>& images);

 private:
  EmbeddingEngine(std::shared_ptr<nitro_onnx::session::NativeSession> session, Options options,
                  std::int32_t dimensions);

  std::int32_t resolveDimensions() const;
  std::vector<std::vector<float>> reduce(const nitro_onnx::core::Tensor& tensor,
                                         std::size_t expectedCount) const;

  std::shared_ptr<nitro_onnx::session::NativeSession> session_;
  Options options_;
  std::int32_t dimensions_ = 0;

  // The plan depends on the source extent, just as it does for a detector.
  std::mutex compileMutex_;
  nitro_onnx::vision::PreprocessPlan plan_;
  bool sourceKnown_ = false;
  std::int32_t sourceWidth_ = 0;
  std::int32_t sourceHeight_ = 0;
  nitro_onnx::vision::PixelFormat sourceFormat_ = nitro_onnx::vision::PixelFormat::Unknown;
  bool batchSupported_ = false;
};

// Shape inference is shared with the two objects so a fixed NCHW/NHWC model
// never gets a guessed extent.
nitro_onnx::vision::PreprocessOptions embeddingPreprocess(
    const nitro_onnx::core::TensorInfo& input, const std::optional<DetectorInput>& config,
    std::int32_t fallbackExtent);

}  // namespace margelo::nitro::onnx::vision
