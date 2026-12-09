#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "nitro_onnx/core/native_result.hpp"
#include "nitro_onnx/integration/detector_stage.hpp"
#include "nitro_onnx/integration/export.hpp"
#include "nitro_onnx/models/ocr.hpp"
#include "nitro_onnx/vision/pipeline_stage.hpp"
#include "nitro_onnx/vision/preprocess.hpp"
#include "nitro_onnx/vision/warp.hpp"

namespace nitro_onnx::integration {

namespace stage_keys {
// Detector writes `kDetections`; OCR reads it and writes `kText`, one object per
// line, flattened the same way boxes are.
inline constexpr std::string_view kText = "text";
// Declares how the stage reads a subsampled frame; see OcrStageOptions. A string
// key so the same declaration works from JS without a codegen'd enum.
inline constexpr std::string_view kColorMatrix = "colorMatrix";
}  // namespace stage_keys

// One region to read: the detector's geometry when it has one, because a warp
// along a tilted quad rectifies the line, while its axis-aligned bounds would
// squeeze a rotated line into a strip the recogniser cannot read.
struct OcrRegion {
  vision::BoxF bounds;              // axis-aligned, source pixels
  std::optional<vision::Quad> quad;  // absent for a plain YOLO box
};

// How to read the frame this stage got. A camera hands the stage subsampled
// YUV, and a quad warp cannot sample a chroma plane with one coordinate pair per
// output pixel: the backend converts the frame to RGB888 first, which needs an
// explicit matrix because the frame's own colour metadata does not survive.
struct OcrStageOptions {
  std::optional<vision::YuvMatrix> colorMatrix;
  std::optional<std::int32_t> frameRotation;
};

// What an OCR stage needs from the object that owns the session: a snapshot of
// the currently loaded recogniser (and optional classifier), turned into text.
// The stage does not know about loads, reloads or charsets.
class NITRO_ONNX_INTEGRATION_API IOcrBackend {
 public:
  virtual ~IOcrBackend() = default;
  // One region per line, source pixels. An empty list is legal — the frame
  // simply had nothing to read — but the backend still checks that a recogniser
  // is loaded before returning empty, so a misconfigured pipeline says so.
  virtual core::NativeResult<std::vector<models::RecognizedLine>> recognize(
      const std::shared_ptr<vision::NativeImage>& image,
      const std::vector<OcrRegion>& regions, const OcrStageOptions& options) = 0;
};

// Reads `detections` written by a detector stage and writes `text`.
//
// The dependency on `detections` is a contract, not a guess: a pipeline whose
// first link is this stage has no boxes, and inventing a whole-image box would
// quietly produce one line of garbage instead of an error. Degenerate boxes are
// skipped, because a detector is allowed to emit a few and one bad box should
// cost one line, not the frame.
class NITRO_ONNX_INTEGRATION_API OcrStage final : public vision::IPipelineStage {
 public:
  explicit OcrStage(std::shared_ptr<IOcrBackend> backend);

  core::NativeStatus run(const std::shared_ptr<vision::NativeImage>& image,
                         const std::shared_ptr<margelo::nitro::AnyMap>& context,
                         vision::IPayloadSink* sink = nullptr) override;

 private:
  std::shared_ptr<IOcrBackend> backend_;
};

// The value format of `text`, shared by every stage that produces or consumes it.
void writeTextLines(const std::shared_ptr<margelo::nitro::AnyMap>& context,
                    const std::vector<models::RecognizedLine>& lines);

// Empty when the key is absent or not an array. Malformed entries are skipped.
std::vector<models::RecognizedLine> readTextLines(const std::shared_ptr<margelo::nitro::AnyMap>& context);

}  // namespace nitro_onnx::integration
