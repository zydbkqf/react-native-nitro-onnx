#pragma once

#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "nitro_onnx/core/native_result.hpp"
#include "nitro_onnx/integration/export.hpp"
#include "nitro_onnx/models/segmentation.hpp"
#include "nitro_onnx/vision/pipeline_stage.hpp"

namespace nitro_onnx::integration {

namespace stage_keys {
// A segmenter writes `segments` (geometry) and a same-named uint8 payload (masks).
// Unlike `detections` and `text` this key has no consumer today: masks are a
// terminal result, and a per-instance downstream step (mask-to-box, mask-crop
// OCR) would be its own stage with its own key.
inline constexpr std::string_view kSegments = "segments";
}  // namespace stage_keys

// What a segmenter stage needs from the object that owns the session.
//
// No input region: a segmentation model consumes the whole frame and produces
// instances. Anything that narrows the input is a crop decision, and a crop
// decision belongs to whoever assembled the pipeline.
class NITRO_ONNX_INTEGRATION_API ISegmenterBackend {
 public:
  virtual ~ISegmenterBackend() = default;
  virtual core::NativeResult<std::vector<models::Segmentation>> segment(
      const std::shared_ptr<vision::NativeImage>& image) = 0;
};

// Runs one segmentation model over the frame and writes its instances.
//
// Geometry goes into the context; the masks go into the payload sink as one
// uint8 tensor (`rows` = masks, `dims` = width * height). A 512x512 mask is
// 350 kB as base64 text and 256 kB as bytes — the byte path is the only one
// where the cost is proportional to the data. `maxMaskExtent` on the object
// remains the real lever.
class NITRO_ONNX_INTEGRATION_API SegmenterStage final : public vision::IPipelineStage {
 public:
  explicit SegmenterStage(std::shared_ptr<ISegmenterBackend> backend);

  core::NativeStatus run(const std::shared_ptr<vision::NativeImage>& image,
                         const std::shared_ptr<margelo::nitro::AnyMap>& context,
                         vision::IPayloadSink* sink = nullptr) override;

 private:
  std::shared_ptr<ISegmenterBackend> backend_;
};

// Value format of `segments`: one object per instance,
// `{classId, score, x0, y0, x1, y1, width, height, maskRow}`.
//
// `maskRow` is the row of that instance's mask in the `segments` payload, or -1
// when the instance has no usable mask (no sink, empty mask, or a mask whose
// size differs from the first one). Row-major `width` × `height`, `255` inside,
// `0` outside, anchored at `(x0, y0)`.
//
// Masks are never truncated to fit a ragged set: a truncated mask is a wrong
// mask, and a consumer would read a shape it did not ask for.
void writeSegments(const std::shared_ptr<margelo::nitro::AnyMap>& context,
                   vision::IPayloadSink* sink,
                   const std::vector<models::Segmentation>& segments);

// Geometry only. `mask` comes back empty: the bytes live in the payload,
// addressed by `maskRow`. Entries whose `width`/`height` are not positive are
// skipped — they describe a mask that cannot exist.
std::vector<models::Segmentation> readSegments(const std::shared_ptr<margelo::nitro::AnyMap>& context);

}  // namespace nitro_onnx::integration
