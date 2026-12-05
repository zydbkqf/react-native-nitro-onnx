#pragma once

#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "nitro_onnx/core/native_result.hpp"
#include "nitro_onnx/integration/export.hpp"
#include "nitro_onnx/vision/pipeline_stage.hpp"

namespace nitro_onnx::integration {

namespace stage_keys {
// A whole-image embedder writes `embedding`; it reads nothing.
inline constexpr std::string_view kEmbedding = "embedding";
}  // namespace stage_keys

class NITRO_ONNX_INTEGRATION_API IEmbedderBackend {
 public:
  virtual ~IEmbedderBackend() = default;
  virtual core::NativeResult<std::vector<float>> embed(
      const std::shared_ptr<vision::NativeImage>& image) = 0;
};

// Runs one image-to-vector model over the whole frame and writes `embedding`.
//
// Whole frame, not per-detection crops: an embedder classifies what it is given,
// and choosing the crop is an assembly decision that a second stage (or a
// detector in front) already expresses. This stage is the shortest in the
// package — one input, one vector — and it exists because "the camera should
// produce a vector per frame" is a legitimate pipeline with no stage in front of
// it, and `frameSource` alone gives JS no vector at all.
class NITRO_ONNX_INTEGRATION_API EmbedderStage final : public vision::IPipelineStage {
 public:
  explicit EmbedderStage(std::shared_ptr<IEmbedderBackend> backend);

  core::NativeStatus run(const std::shared_ptr<vision::NativeImage>& image,
                         const std::shared_ptr<margelo::nitro::AnyMap>& context,
                         vision::IPayloadSink* sink = nullptr) override;

 private:
  std::shared_ptr<IEmbedderBackend> backend_;
};

// Writes the vector as a payload: one row, `values.size()` dims.
//
// Not into the context: a 512-dimension embedding is ~7 kB of text plus 512
// boxed numbers per frame, and the frame context is a JSON value domain. The
// bytes travel beside the JSON (`payloadKeys` lists `embedding`) and the frame
// buffer is never involved — `values` is already a copy of the model output.
//
// An empty vector is still written (dims 0): the key exists either way, so a
// consumer can tell "ran and produced nothing" from "never ran".
void writeEmbedding(vision::IPayloadSink& sink, const std::vector<float>& values);

}  // namespace nitro_onnx::integration
