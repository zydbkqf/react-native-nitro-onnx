#pragma once

#include <array>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "nitro_onnx/core/native_result.hpp"
#include "nitro_onnx/integration/export.hpp"
#include "nitro_onnx/vision/pipeline_stage.hpp"
#include "nitro_onnx/vision/image_geometry.hpp"
#include "nitro_onnx/vision/preprocess.hpp"

namespace nitro_onnx::models {
struct FaceEmbedding;
}  // namespace nitro_onnx::models

namespace nitro_onnx::integration {

namespace stage_keys {
// A face recogniser writes `faces`. It reads `detections` like the OCR stage.
inline constexpr std::string_view kFaces = "faces";
// Same key the OCR stage reads, and for the same reason: a camera frame arrives
// subsampled and no stage can invent the matrix that turns chroma into colour.
inline constexpr std::string_view kFaceColorMatrix = "colorMatrix";
}  // namespace stage_keys

// What the stage parses out of the context before calling the backend.
struct FaceStageOptions {
  // Absent for a decoded image, which is already packed. Required for a camera
  // frame: a projective crop cannot sample a chroma plane.
  std::optional<vision::YuvMatrix> colorMatrix;
};

// One face to crop, in source pixels.
//
// `landmarks` is the ArcFace five-point order (left eye, right eye, nose,
// mouth-left, mouth-right). BlazeFace gives six different points — two eyes,
// nose, mouth centre, two ears — so the stage builds the five it needs instead
// of forwarding six and letting the recogniser take the first five: that would
// line up the ears as mouth corners and produce a vector of the wrong crop. The
// two mouth corners are estimated from the mouth centre along the eye axis, so
// an in-plane rotation still reaches the affine solve.
struct FaceTarget {
  vision::BoxF box;
  std::optional<std::array<vision::PointF, 5>> landmarks;
  // Detector confidence, carried through so `faces` keeps the numbers that
  // explain which crop the vector belongs to. The embedding is not a score.
  float score = 0.0f;
};

// What a face stage needs from the object that owns the session.
class NITRO_ONNX_INTEGRATION_API IFaceBackend {
 public:
  virtual ~IFaceBackend() = default;
  // An empty list is legal — the frame had no faces — but the backend still
  // checks that a model is loaded before returning empty, so a pipeline that
  // forgot to load says so on the first frame.
  virtual core::NativeResult<std::vector<models::FaceEmbedding>> recognize(
      const std::shared_ptr<vision::NativeImage>& image,
      const std::vector<FaceTarget>& targets, const FaceStageOptions& options) = 0;
};

// Reads `detections` and writes `faces`.
//
// Same dependency as the OCR stage: absent key is a pipeline mistake, empty
// array is a normal frame with no faces. A degenerate box is skipped, and so is
// a box that aliases another one exactly — two faces on the same pixels are a
// detector artefact, and running the same crop twice buys nothing.
class NITRO_ONNX_INTEGRATION_API FaceStage final : public vision::IPipelineStage {
 public:
  explicit FaceStage(std::shared_ptr<IFaceBackend> backend);

  core::NativeStatus run(const std::shared_ptr<vision::NativeImage>& image,
                         const std::shared_ptr<margelo::nitro::AnyMap>& context,
                         vision::IPayloadSink* sink = nullptr) override;

 private:
  std::shared_ptr<IFaceBackend> backend_;
};

// Value format of `faces`: one object per face —
// `{ classId, score, x0, y0, x1, y1, embeddingRow }` — and one payload under the
// same key holding the vectors, `rows = faces with a vector`, `dims = the
// vector length`, row-major.
//
// `embeddingRow` is -1 for a face whose vector was missing or had a different
// length than the first face's: a ragged payload would be unreadable, and
// dropping the whole frame because one vector is 128 instead of 512 would be
// worse than keeping the box and saying "no vector here".
//
// The bytes are a copy of the model output, so this never touches the frame
// buffer's lifetime — the frame may be released while JS still holds the array.
void writeFaces(const std::shared_ptr<margelo::nitro::AnyMap>& context,
                vision::IPayloadSink* sink, const std::vector<models::FaceEmbedding>& faces);

// Geometry and class only: the vectors are in the payload, not the context.
std::vector<models::FaceEmbedding> readFaces(const std::shared_ptr<margelo::nitro::AnyMap>& context);

}  // namespace nitro_onnx::integration
