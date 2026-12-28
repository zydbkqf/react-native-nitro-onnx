#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "HybridOcrSpec.hpp"

#include "nitro_onnx/integration/ocr_stage.hpp"
#include "nitro_onnx/session/native_session.hpp"
#include "nitro_onnx/vision/native_access.hpp"
#include "nitro_onnx/vision/preprocess.hpp"

namespace margelo::nitro::onnx::vision {

// Recognition-only OCR: one PaddleOCR rec session, one charset, and one crop
// plan per passed box. Detection is the caller's job, so this object never
// guesses whether a model has a detection head.
class OcrObject final : public HybridOcrSpec {
 public:
  OcrObject();

  std::shared_ptr<Promise<void>> loadFromFile(const std::string& path,
                                              const std::optional<OcrConfig>& config) override;
  std::shared_ptr<Promise<void>> loadFromBytes(const std::shared_ptr<ArrayBuffer>& bytes,
                                               const std::optional<OcrConfig>& config) override;
  std::shared_ptr<Promise<void>> loadClassifierFromFile(
      const std::string& path, const std::optional<OcrClassifierConfig>& config) override;
  std::shared_ptr<Promise<void>> loadClassifierFromBytes(
      const std::shared_ptr<ArrayBuffer>& bytes,
      const std::optional<OcrClassifierConfig>& config) override;
  void unload() override;

  std::vector<ExecutionEvidence> executionEvidence() override;

  DetectorState getState() override;
  DetectorState getClassifierState() override;
  std::vector<std::string> getCharset() override;
  std::vector<std::string> getClassifierLabels() override;

  std::shared_ptr<Promise<std::vector<TextLine>>> recognizeImage(
      const std::shared_ptr<HybridImageSpec>& image,
      const std::vector<TextRegion>& boxes) override;

  // Handle of this recogniser as a pipeline stage, same shape as the detector's:
  // a number, registered lazily on first read, held weakly by the registry.
  double getStageHandle() override;

 private:
  struct InputShape {
    std::int32_t height = 48;
    // 0 means the model leaves width dynamic; each crop then gets a width from
    // its aspect ratio, following PaddleOCR's minimum of 320 pixels.
    std::int32_t width = 0;
    // Dynamic width is capped so an extreme crop cannot request a huge tensor.
    std::int32_t maxWidth = 4096;
    nitro_onnx::vision::TensorLayout layout = nitro_onnx::vision::TensorLayout::NCHW;
    nitro_onnx::vision::NormalizeOptions normalize;
  };

  struct Loaded {
    std::shared_ptr<nitro_onnx::session::NativeSession> session;
    std::vector<std::string> charset;
    std::string inputName;
    std::string outputName;
    std::int32_t blankIndex = 0;
    bool softmax = false;
    InputShape input;
  };

  struct ClassifierLoaded {
    std::shared_ptr<nitro_onnx::session::NativeSession> session;
    std::vector<std::string> labels;
    std::string inputName;
    std::string outputName;
    InputShape input;
  };

  std::shared_ptr<Promise<void>> load(std::vector<std::uint8_t> bytes, std::string path,
                                      const std::optional<OcrConfig>& config);

  std::shared_ptr<Promise<void>> loadClassifier(
      std::vector<std::uint8_t> bytes, std::string path,
      const std::optional<OcrClassifierConfig>& config);

  // Static: recognition must keep working after the JS handle is released, and
  // it only needs `loaded`, the optional classifier, `image` and `boxes`.
  // `options` says how to read a subsampled frame: the camera path feeds YUV and
  // the warp needs packed RGB, so the frame is converted once per call.
  static std::vector<TextLine> recognize(
      const std::shared_ptr<Loaded>& loaded,
      const std::shared_ptr<ClassifierLoaded>& classifier,
      const std::shared_ptr<nitro_onnx::vision::NativeImage>& image,
      const std::vector<TextRegion>& boxes,
      const nitro_onnx::integration::OcrStageOptions& options = {});

  // Shared with the load worker so a load outliving the JS handle never touches
  // a destroyed `this`.
  struct State {
    std::mutex mutex;
    DetectorState state = DetectorState::IDLE;
    std::shared_ptr<Loaded> loaded;
    std::uint64_t generation = 0;
    DetectorState classifierState = DetectorState::IDLE;
    std::shared_ptr<ClassifierLoaded> classifier;
    std::uint64_t classifierGeneration = 0;
  };

  std::shared_ptr<State> state_ = std::make_shared<State>();

  // What the stage asks of this object. The state is held weakly on purpose: a
  // stage that outlived the hybrid would run a session nobody owns.
  class StageBackend final : public nitro_onnx::integration::IOcrBackend {
   public:
    StageBackend(std::shared_ptr<Loaded> loaded, std::shared_ptr<ClassifierLoaded> classifier);

    nitro_onnx::core::NativeResult<std::vector<nitro_onnx::models::RecognizedLine>> recognize(
        const std::shared_ptr<nitro_onnx::vision::NativeImage>& image,
        const std::vector<nitro_onnx::integration::OcrRegion>& regions,
        const nitro_onnx::integration::OcrStageOptions& options) override;

   private:
    std::shared_ptr<Loaded> loaded_;
    std::shared_ptr<ClassifierLoaded> classifier_;
  };

  // Owned, not temporary: `stageHandleOf` only stores a weak reference.
  std::mutex stageMutex;
  std::shared_ptr<nitro_onnx::integration::OcrStage> stage;
  std::shared_ptr<Loaded> stageLoaded_;
  std::shared_ptr<ClassifierLoaded> stageClassifier_;
  std::uint64_t stageHandle_ = 0;
};

}  // namespace margelo::nitro::onnx::vision
