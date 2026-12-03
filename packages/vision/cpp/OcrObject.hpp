#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "HybridOcrSpec.hpp"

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

  DetectorState getState() override;
  std::vector<std::string> getCharset() override;

  std::shared_ptr<Promise<std::vector<TextLine>>> recognizeImage(
      const std::shared_ptr<HybridImageSpec>& image,
      const std::vector<TextRegion>& boxes) override;

 private:
  struct InputShape {
    std::int32_t height = 48;
    // 0 means the model leaves width dynamic; each crop then gets a width from
    // its aspect ratio, following PaddleOCR's minimum of 320 pixels.
    std::int32_t width = 0;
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

  std::shared_ptr<Promise<void>> load(std::vector<std::uint8_t> bytes, std::string path,
                                      const std::optional<OcrConfig>& config);

  std::vector<TextLine> recognize(const std::shared_ptr<Loaded>& loaded,
                                  const std::shared_ptr<nitro_onnx::vision::NativeImage>& image,
                                  const std::vector<TextRegion>& boxes);

  std::mutex stateMutex_;
  DetectorState state_ = DetectorState::IDLE;
  std::shared_ptr<Loaded> loaded_;
  std::uint64_t loadGeneration_ = 0;
};

}  // namespace margelo::nitro::onnx::vision
