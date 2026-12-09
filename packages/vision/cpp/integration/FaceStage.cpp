#include "nitro_onnx/integration/face_stage.hpp"

#if defined(NITRO_ONNX_INTEGRATION_HAVE_ANYMAP)

#include <array>
#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <variant>

#include <NitroModules/AnyMap.hpp>

#include "nitro_onnx/integration/detector_stage.hpp"
#include "nitro_onnx/models/face.hpp"

namespace nitro_onnx::integration {
namespace {

using margelo::nitro::AnyArray;
using margelo::nitro::AnyMap;
using margelo::nitro::AnyObject;
using margelo::nitro::AnyValue;

double readNumber(const AnyObject& object, const char* key, double fallback = 0.0) {
  const auto it = object.find(key);
  if (it == object.end()) {
    return fallback;
  }
  if (const auto value = std::get_if<double>(&it->second); value != nullptr) {
    return *value;
  }
  if (const auto value = std::get_if<std::int64_t>(&it->second); value != nullptr) {
    return static_cast<double>(*value);
  }
  return fallback;
}

// The vector does not go into the object. `embeddingRow` is its row in the
// `faces` payload, or -1 when this face has no vector (a short one, or a
// different dimension than the first face's).
AnyObject faceToObject(const models::FaceEmbedding& face, std::int64_t embeddingRow) {
  AnyObject object;
  object.reserve(7);
  object.emplace("classId", AnyValue{static_cast<std::int64_t>(face.classId)});
  object.emplace("score", AnyValue{static_cast<double>(face.score)});
  object.emplace("x0", AnyValue{static_cast<double>(face.box.x0)});
  object.emplace("y0", AnyValue{static_cast<double>(face.box.y0)});
  object.emplace("x1", AnyValue{static_cast<double>(face.box.x1)});
  object.emplace("y1", AnyValue{static_cast<double>(face.box.y1)});
  object.emplace("embeddingRow", AnyValue{embeddingRow});
  return object;
}

}  // namespace

namespace {

// ArcFace order is left eye, right eye, nose, mouth-left, mouth-right. BlazeFace
// names its six points, so pick the four that carry the geometry and split the
// mouth centre along the eye axis to get the two corners. Ear points are dropped:
// they sit outside the crop and would skew the solve.
std::optional<std::array<vision::PointF, 5>> landmarksFromKeypoints(
    const models::Detection& detection) {
  if (!detection.keypoints.has_value()) {
    return std::nullopt;
  }
  std::optional<vision::PointF> leftEye;
  std::optional<vision::PointF> rightEye;
  std::optional<vision::PointF> nose;
  std::optional<vision::PointF> mouth;
  for (const models::Keypoint& keypoint : *detection.keypoints) {
    if (keypoint.name == "left_eye") {
      leftEye = keypoint.point;
    } else if (keypoint.name == "right_eye") {
      rightEye = keypoint.point;
    } else if (keypoint.name == "nose") {
      nose = keypoint.point;
    } else if (keypoint.name == "mouth") {
      mouth = keypoint.point;
    }
  }
  if (!leftEye || !rightEye || !nose || !mouth) {
    return std::nullopt;
  }
  // The names are the model's own labels, not this frame's geometry: a turned
  // phone rewrites which eye lands where, and a similarity solve cannot fix a
  // mirrored triangle. So the order is chosen by handedness instead — the
  // template's (eye, eye, nose) triangle turns one way, and the source is made
  // to match it. That also keeps the mouth corners on the same side.
  vision::PointF eyeA = *leftEye;
  vision::PointF eyeB = *rightEye;
  {
    const float cross = (eyeB.x - eyeA.x) * (nose->y - eyeA.y) -
                        (eyeB.y - eyeA.y) * (nose->x - eyeA.x);
    if (cross < 0.0f) {
      std::swap(eyeA, eyeB);
    }
  }
  const float dx = eyeB.x - eyeA.x;
  const float dy = eyeB.y - eyeA.y;
  const float eyeDistance = std::sqrt(dx * dx + dy * dy);
  if (!(eyeDistance > 1.0f)) {
    return std::nullopt;
  }
  const float ax = dx / eyeDistance;
  const float ay = dy / eyeDistance;
  // Template mouth width is 0.83 of the eye distance, so half of it is 0.41.
  const float halfMouth = eyeDistance * 0.41f;
  return std::array<vision::PointF, 5>{{
      eyeA,
      eyeB,
      *nose,
      vision::PointF{mouth->x - ax * halfMouth, mouth->y - ay * halfMouth},
      vision::PointF{mouth->x + ax * halfMouth, mouth->y + ay * halfMouth},
  }};
}

}  // namespace

FaceStage::FaceStage(std::shared_ptr<IFaceBackend> backend): backend_(std::move(backend)) {}

core::NativeStatus FaceStage::run(const std::shared_ptr<vision::NativeImage>& image,
                                  const std::shared_ptr<AnyMap>& context,
                                  vision::IPayloadSink* sink) {
  if (backend_ == nullptr) {
    return core::NativeError{core::Error::Code::InvalidArgument, "face stage has no backend"};
  }
  if (image == nullptr) {
    return core::NativeError{core::Error::Code::InvalidArgument, "face stage got a null image"};
  }
  if (context == nullptr) {
    return core::NativeError{core::Error::Code::InvalidArgument, "face stage got a null context"};
  }

  // Absent is different from empty, same rule as the OCR stage: no `detections`
  // means no detector in front, and a whole-frame face crop would be a guess.
  if (!context->isArray(std::string(stage_keys::kDetections))) {
    return core::NativeError{core::Error::Code::InvalidArgument,
                             "face stage needs a detector in front of it: no \"detections\" in the context"};
  }

  const std::vector<models::Detection> detections = readDetections(context);
  std::vector<FaceTarget> targets;
  targets.reserve(detections.size());
  for (const auto& detection : detections) {
    const vision::BoxF& box = detection.box;
    if (!(box.x1 > box.x0) || !(box.y1 > box.y0)) {
      continue;
    }
    bool duplicate = false;
    for (const FaceTarget& kept : targets) {
      if (kept.box.x0 == box.x0 && kept.box.y0 == box.y0 && kept.box.x1 == box.x1 &&
          kept.box.y1 == box.y1) {
        duplicate = true;
        break;
      }
    }
    if (duplicate) {
      continue;
    }
    FaceTarget target;
    target.box = box;
    target.score = detection.score;
    target.landmarks = landmarksFromKeypoints(detection);
    targets.push_back(std::move(target));
  }

  FaceStageOptions options;
  if (context->contains(std::string(stage_keys::kFaceColorMatrix))) {
    if (!context->isObject(std::string(stage_keys::kFaceColorMatrix))) {
      return core::NativeError{
          core::Error::Code::InvalidArgument,
          "face stage: colorMatrix must be an object { space, range }"};
    }
    const AnyValue value = context->getAny(std::string(stage_keys::kFaceColorMatrix));
    const auto* object = std::get_if<AnyObject>(&value);
    if (object == nullptr) {
      return core::NativeError{core::Error::Code::InvalidArgument,
                               "face stage: colorMatrix must be an object { space, range }"};
    }
    const auto space = object->find("space");
    const auto range = object->find("range");
    const auto* spaceText =
        space == object->end() ? nullptr : std::get_if<std::string>(&space->second);
    const auto* rangeText =
        range == object->end() ? nullptr : std::get_if<std::string>(&range->second);
    vision::YuvMatrix matrix;
    if (spaceText == nullptr || rangeText == nullptr ||
        !(*spaceText == "bt601" || *spaceText == "bt709") ||
        !(*rangeText == "limited" || *rangeText == "full")) {
      return core::NativeError{
          core::Error::Code::InvalidArgument,
          "face stage: colorMatrix must be { space: \"bt601\" | \"bt709\", range: \"limited\" | \"full\" }"};
    }
    matrix.space = *spaceText == "bt601" ? vision::ColorSpace::BT601 : vision::ColorSpace::BT709;
    matrix.range = *rangeText == "limited" ? vision::ColorRange::Limited : vision::ColorRange::Full;
    options.colorMatrix = matrix;
  }

  core::NativeResult<std::vector<models::FaceEmbedding>> result =
      backend_->recognize(image, targets, options);
  if (const auto* error = std::get_if<core::NativeError>(&result); error != nullptr) {
    return *error;
  }

  writeFaces(context, sink, std::get<std::vector<models::FaceEmbedding>>(result));
  return std::monostate{};
}

void writeFaces(const std::shared_ptr<AnyMap>& context, vision::IPayloadSink* sink,
                const std::vector<models::FaceEmbedding>& faces) {
  if (context == nullptr) {
    return;
  }

  // One rectangular payload for all faces: a row is a face, a column a dimension.
  // The dimension comes from the first vector that has one; a face whose vector
  // has a different length would make the payload ragged, so it gets row -1 and
  // stays in the JSON without a vector — visible, not silently truncated.
  std::size_t dims = 0;
  for (const auto& face : faces) {
    if (!face.embedding.empty()) {
      dims = face.embedding.size();
      break;
    }
  }

  vision::TensorBlob blob;
  blob.key = std::string(stage_keys::kFaces);
  blob.dims = static_cast<std::uint32_t>(dims);

  AnyArray entries;
  entries.reserve(faces.size());
  for (const auto& face : faces) {
    std::int64_t row = -1;
    if (dims != 0 && face.embedding.size() == dims) {
      row = static_cast<std::int64_t>(blob.rows);
      ++blob.rows;
      blob.values.insert(blob.values.end(), face.embedding.begin(), face.embedding.end());
    }
    entries.emplace_back(AnyValue{faceToObject(face, row)});
  }
  context->setArray(std::string(stage_keys::kFaces), entries);

  // No vector at all is a normal frame: `faces` is written, the payload is not.
  if (blob.rows != 0) {
    if (sink == nullptr) {
      // Without a sink the rows would point at nothing, so the JSON must not
      // claim vectors exist. Keep the boxes, drop the rows.
      AnyArray boxes;
      boxes.reserve(faces.size());
      for (const auto& face : faces) {
        boxes.emplace_back(AnyValue{faceToObject(face, -1)});
      }
      context->setArray(std::string(stage_keys::kFaces), boxes);
      return;
    }
    sink->write(std::move(blob));
  }
}

std::vector<models::FaceEmbedding> readFaces(const std::shared_ptr<AnyMap>& context) {
  std::vector<models::FaceEmbedding> faces;
  if (context == nullptr || !context->isArray(std::string(stage_keys::kFaces))) {
    return faces;
  }

  const AnyValue value = context->getAny(std::string(stage_keys::kFaces));
  const auto* entries = std::get_if<AnyArray>(&value);
  if (entries == nullptr) {
    return faces;
  }

  // Geometry only: the vectors live in the `faces` payload, addressed by
  // `embeddingRow`. Reading them back through the context would mean rebuilding
  // the very number arrays the payload exists to avoid.
  faces.reserve(entries->size());
  for (const auto& entry : *entries) {
    const auto* object = std::get_if<AnyObject>(&entry);
    if (object == nullptr) {
      continue;
    }

    models::FaceEmbedding face;
    face.classId = static_cast<std::int32_t>(readNumber(*object, "classId", -1));
    face.score = static_cast<float>(readNumber(*object, "score"));
    face.box.x0 = static_cast<float>(readNumber(*object, "x0"));
    face.box.y0 = static_cast<float>(readNumber(*object, "y0"));
    face.box.x1 = static_cast<float>(readNumber(*object, "x1"));
    face.box.y1 = static_cast<float>(readNumber(*object, "y1"));
    faces.push_back(std::move(face));
  }
  return faces;
}

}  // namespace nitro_onnx::integration

#endif  // NITRO_ONNX_INTEGRATION_HAVE_ANYMAP
