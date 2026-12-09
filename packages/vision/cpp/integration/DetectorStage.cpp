#include "nitro_onnx/integration/detector_stage.hpp"

#if defined(NITRO_ONNX_INTEGRATION_HAVE_ANYMAP)

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <variant>

#include <NitroModules/AnyMap.hpp>

namespace nitro_onnx::integration {
namespace {

using margelo::nitro::AnyArray;
using margelo::nitro::AnyMap;
using margelo::nitro::AnyObject;
using margelo::nitro::AnyValue;

double readDouble(const AnyObject& object, const char* key, double fallback = 0.0) {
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

AnyObject boxToObject(const models::Detection& detection) {
  AnyObject object;
  object.reserve(10);
  object.emplace("classId", AnyValue{static_cast<std::int64_t>(detection.classId)});
  object.emplace("score", AnyValue{static_cast<double>(detection.score)});
  object.emplace("x0", AnyValue{static_cast<double>(detection.box.x0)});
  object.emplace("y0", AnyValue{static_cast<double>(detection.box.y0)});
  object.emplace("x1", AnyValue{static_cast<double>(detection.box.x1)});
  object.emplace("y1", AnyValue{static_cast<double>(detection.box.y1)});

  if (detection.quad.has_value()) {
    AnyArray quad;
    quad.reserve(8);
    for (std::size_t i = 0; i < 4; ++i) {
      quad.emplace_back(AnyValue{static_cast<double>(detection.quad->operator[](i).x)});
      quad.emplace_back(AnyValue{static_cast<double>(detection.quad->operator[](i).y)});
    }
    object.emplace("quad", AnyValue{std::move(quad)});
  }

  if (detection.keypoints.has_value()) {
    AnyArray points;
    points.reserve(detection.keypoints->size());
    for (const auto& keypoint : *detection.keypoints) {
      AnyObject point;
      point.reserve(4);
      point.emplace("x", AnyValue{static_cast<double>(keypoint.point.x)});
      point.emplace("y", AnyValue{static_cast<double>(keypoint.point.y)});
      point.emplace("score", AnyValue{static_cast<double>(keypoint.score)});
      point.emplace("name", AnyValue{keypoint.name});
      points.emplace_back(AnyValue{std::move(point)});
    }
    object.emplace("keypoints", AnyValue{std::move(points)});
  }
  return object;
}

// Reads `colorMatrix` as { space: "bt601"|"bt709", range: "limited"|"full" }.
// Absent is different from malformed: absent means the producer declared nothing,
// malformed means the producer is broken and the frame fails rather than
// silently converting with the wrong matrix.
core::NativeResult<std::optional<vision::YuvMatrix>> readColorMatrix(
    const std::shared_ptr<AnyMap>& context) {
  const std::string key("colorMatrix");
  if (!context->contains(key)) {
    return std::nullopt;
  }
  if (!context->isObject(key)) {
    return core::NativeError{core::Error::Code::InvalidArgument,
                             "colorMatrix must be an object { space, range }"};
  }
  const AnyValue value = context->getAny(key);
  const auto* object = std::get_if<AnyObject>(&value);
  if (object == nullptr) {
    return core::NativeError{core::Error::Code::InvalidArgument,
                             "colorMatrix must be an object { space, range }"};
  }
  const auto space = object->find("space");
  const auto range = object->find("range");
  const auto* spaceText = space == object->end() ? nullptr : std::get_if<std::string>(&space->second);
  const auto* rangeText = range == object->end() ? nullptr : std::get_if<std::string>(&range->second);
  if (spaceText == nullptr || rangeText == nullptr ||
      !(*spaceText == "bt601" || *spaceText == "bt709") ||
      !(*rangeText == "limited" || *rangeText == "full")) {
    return core::NativeError{
        core::Error::Code::InvalidArgument,
        "colorMatrix must be { space: \"bt601\" | \"bt709\", range: \"limited\" | \"full\" }"};
  }
  vision::YuvMatrix matrix;
  matrix.space = *spaceText == "bt601" ? vision::ColorSpace::BT601 : vision::ColorSpace::BT709;
  matrix.range = *rangeText == "limited" ? vision::ColorRange::Limited : vision::ColorRange::Full;
  return std::optional<vision::YuvMatrix>(matrix);
}

}  // namespace

DetectorStage::DetectorStage(std::shared_ptr<IDetectorBackend> backend): backend_(std::move(backend)) {}

core::NativeStatus DetectorStage::run(const std::shared_ptr<vision::NativeImage>& image,
                                      const std::shared_ptr<AnyMap>& context,
                                      vision::IPayloadSink* /*sink*/) {
  if (backend_ == nullptr) {
    return core::NativeError{core::Error::Code::InvalidArgument, "detector stage has no backend"};
  }
  if (image == nullptr) {
    return core::NativeError{core::Error::Code::InvalidArgument, "detector stage got a null image"};
  }
  if (context == nullptr) {
    return core::NativeError{core::Error::Code::InvalidArgument, "detector stage got a null context"};
  }

  // Same key the OCR and face stages read: the capture adapter declares what its
  // planes mean, and this stage only passes it on. A frame without one stays
  // ambiguous, and the plan says so when it needs to convert chroma.
  const core::NativeResult<std::optional<vision::YuvMatrix>> matrix = readColorMatrix(context);
  if (const auto* error = std::get_if<core::NativeError>(&matrix); error != nullptr) {
    return *error;
  }
  // The same per-frame orientation the OCR stage reads. Only multiples of 90
  // make sense for a buffer, and a value the camera cannot have produced is a
  // broken producer: fail the frame rather than guess a direction.
  std::int32_t frameRotation = 0;
  if (context->isInt64(std::string(stage_keys::kFrameRotation))) {
    const std::int64_t declared = context->getInt64(std::string(stage_keys::kFrameRotation));
    if (declared % 90 != 0 || declared < 0 || declared > 359) {
      return core::NativeError{core::Error::Code::InvalidArgument,
                               "frameRotation must be 0, 90, 180 or 270, got " +
                                   std::to_string(declared)};
    }
    frameRotation = static_cast<std::int32_t>(declared);
  }

  core::NativeResult<std::vector<models::Detection>> result =
      backend_->detect(image, std::get<std::optional<vision::YuvMatrix>>(matrix), frameRotation);
  if (const auto* error = std::get_if<core::NativeError>(&result); error != nullptr) {
    return *error;
  }

  const auto& detections = std::get<std::vector<models::Detection>>(result);
  writeDetections(context, detections);

  const auto& view = image->view();
  context->setInt64(std::string(stage_keys::kImageWidth), view.width);
  context->setInt64(std::string(stage_keys::kImageHeight), view.height);
  return std::monostate{};
}

void writeDetections(const std::shared_ptr<AnyMap>& context, const std::vector<models::Detection>& detections) {
  if (context == nullptr) {
    return;
  }
  AnyArray boxes;
  boxes.reserve(detections.size());
  for (const auto& detection : detections) {
    boxes.emplace_back(AnyValue{boxToObject(detection)});
  }
  context->setArray(std::string(stage_keys::kDetections), boxes);
}

std::vector<models::Detection> readDetections(const std::shared_ptr<AnyMap>& context) {
  std::vector<models::Detection> detections;
  if (context == nullptr || !context->isArray(std::string(stage_keys::kDetections))) {
    return detections;
  }

  const AnyValue value = context->getAny(std::string(stage_keys::kDetections));
  const auto* boxes = std::get_if<AnyArray>(&value);
  if (boxes == nullptr) {
    return detections;
  }

  detections.reserve(boxes->size());
  for (const auto& entry : *boxes) {
    const auto* object = std::get_if<AnyObject>(&entry);
    if (object == nullptr) {
      continue;
    }
    models::Detection detection;
    detection.classId = static_cast<std::int32_t>(readDouble(*object, "classId", -1.0));
    detection.score = static_cast<float>(readDouble(*object, "score"));
    detection.box.x0 = static_cast<float>(readDouble(*object, "x0"));
    detection.box.y0 = static_cast<float>(readDouble(*object, "y0"));
    detection.box.x1 = static_cast<float>(readDouble(*object, "x1"));
    detection.box.y1 = static_cast<float>(readDouble(*object, "y1"));

    if (const auto quad = object->find("quad"); quad != object->end()) {
      if (const auto* values = std::get_if<AnyArray>(&quad->second); values != nullptr && values->size() == 8) {
        models::Quad corners;
        for (std::size_t i = 0; i < 4; ++i) {
          const double x = std::get<double>(values->at(i * 2));
          const double y = std::get<double>(values->at(i * 2 + 1));
          corners[i] = vision::PointF{static_cast<float>(x), static_cast<float>(y)};
        }
        detection.quad = corners;
      }
    }

    if (const auto points = object->find("keypoints"); points != object->end()) {
      if (const auto* list = std::get_if<AnyArray>(&points->second); list != nullptr) {
        std::vector<models::Keypoint> keypoints;
        keypoints.reserve(list->size());
        for (const auto& item : *list) {
          const auto* point = std::get_if<AnyObject>(&item);
          if (point == nullptr) {
            continue;
          }
          models::Keypoint keypoint;
          keypoint.point = vision::PointF{static_cast<float>(readDouble(*point, "x")),
                                          static_cast<float>(readDouble(*point, "y"))};
          keypoint.score = static_cast<float>(readDouble(*point, "score"));
          if (const auto name = point->find("name"); name != point->end()) {
            if (const auto* text = std::get_if<std::string>(&name->second); text != nullptr) {
              keypoint.name = *text;
            }
          }
          keypoints.push_back(std::move(keypoint));
        }
        detection.keypoints = std::move(keypoints);
      }
    }
    detections.push_back(std::move(detection));
  }
  return detections;
}

}  // namespace nitro_onnx::integration

#endif  // NITRO_ONNX_INTEGRATION_HAVE_ANYMAP
