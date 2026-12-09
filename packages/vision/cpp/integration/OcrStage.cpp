#include "nitro_onnx/integration/ocr_stage.hpp"

#if defined(NITRO_ONNX_INTEGRATION_HAVE_ANYMAP)

#include <cstdint>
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

// `colorMatrix` is a per-stage declaration, not frame data: it says how to read
// the pixels the stage is handed. Only the two supported spaces and ranges parse,
// because an unknown token must fail loudly instead of silently shifting colour.
bool readColorMatrix(const AnyMap& context, vision::YuvMatrix* out) {
  if (!context.isObject(std::string(stage_keys::kColorMatrix))) {
    return false;
  }
  const AnyValue value = context.getAny(std::string(stage_keys::kColorMatrix));
  const auto* object = std::get_if<AnyObject>(&value);
  if (object == nullptr) {
    return false;
  }
  const auto space = object->find("space");
  const auto range = object->find("range");
  if (space == object->end() || range == object->end()) {
    return false;
  }
  const auto* spaceText = std::get_if<std::string>(&space->second);
  const auto* rangeText = std::get_if<std::string>(&range->second);
  if (spaceText == nullptr || rangeText == nullptr) {
    return false;
  }
  if (*spaceText == "bt601") {
    out->space = vision::ColorSpace::BT601;
  } else if (*spaceText == "bt709") {
    out->space = vision::ColorSpace::BT709;
  } else {
    return false;
  }
  if (*rangeText == "limited") {
    out->range = vision::ColorRange::Limited;
  } else if (*rangeText == "full") {
    out->range = vision::ColorRange::Full;
  } else {
    return false;
  }
  return true;
}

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

AnyObject lineToObject(const models::RecognizedLine& line) {
  AnyObject object;
  object.reserve(7);
  object.emplace("text", AnyValue{line.text});
  object.emplace("score", AnyValue{static_cast<double>(line.score)});
  object.emplace("x0", AnyValue{static_cast<double>(line.box.x0)});
  object.emplace("y0", AnyValue{static_cast<double>(line.box.y0)});
  object.emplace("x1", AnyValue{static_cast<double>(line.box.x1)});
  object.emplace("y1", AnyValue{static_cast<double>(line.box.y1)});
  object.emplace("rotation", AnyValue{static_cast<std::int64_t>(line.rotation)});
  return object;
}

}  // namespace

OcrStage::OcrStage(std::shared_ptr<IOcrBackend> backend): backend_(std::move(backend)) {}

core::NativeStatus OcrStage::run(const std::shared_ptr<vision::NativeImage>& image,
                                 const std::shared_ptr<AnyMap>& context,
                                 vision::IPayloadSink* /*sink*/) {
  if (backend_ == nullptr) {
    return core::NativeError{core::Error::Code::InvalidArgument, "ocr stage has no backend"};
  }
  if (image == nullptr) {
    return core::NativeError{core::Error::Code::InvalidArgument, "ocr stage got a null image"};
  }
  if (context == nullptr) {
    return core::NativeError{core::Error::Code::InvalidArgument, "ocr stage got a null context"};
  }

  // Absent is different from empty: no `detections` key means no detector runs
  // before this stage, which is a pipeline mistake. An empty array means the
  // frame had nothing to detect, which is a normal frame.
  if (!context->isArray(std::string(stage_keys::kDetections))) {
    return core::NativeError{core::Error::Code::InvalidArgument,
                             "ocr stage needs a detector in front of it: no \"detections\" in the context"};
  }

  const std::vector<models::Detection> detections = readDetections(context);
  std::vector<OcrRegion> regions;
  regions.reserve(detections.size());
  for (const auto& detection : detections) {
    const vision::BoxF& box = detection.box;
    if (!(box.x1 > box.x0) || !(box.y1 > box.y0)) {
      continue;
    }
    OcrRegion region;
    region.bounds = box;
    if (detection.quad.has_value()) {
      const models::Quad& quad = *detection.quad;
      region.quad = vision::Quad{quad.p0, quad.p1, quad.p2, quad.p3};
    }
    regions.push_back(std::move(region));
  }

  integration::OcrStageOptions options;
  if (context->contains(std::string(stage_keys::kColorMatrix))) {
    vision::YuvMatrix matrix;
    if (!readColorMatrix(*context, &matrix)) {
      return core::NativeError{
          core::Error::Code::InvalidArgument,
          "ocr stage: colorMatrix must be { space: \"bt601\" | \"bt709\", range: \"limited\" | \"full\" }"};
    }
    options.colorMatrix = matrix;
  }

  // The camera publishes this per frame when it knows the frame's orientation.
  // A non-integer value is a broken producer, not a reason to fail the frame:
  // the stage keeps its fallback instead.
  if (context->isInt64(std::string(stage_keys::kFrameRotation))) {
    options.frameRotation = static_cast<std::int32_t>(
        context->getInt64(std::string(stage_keys::kFrameRotation)));
  }

  core::NativeResult<std::vector<models::RecognizedLine>> result =
      backend_->recognize(image, regions, options);
  if (const auto* error = std::get_if<core::NativeError>(&result); error != nullptr) {
    return *error;
  }

  writeTextLines(context, std::get<std::vector<models::RecognizedLine>>(result));
  return std::monostate{};
}

void writeTextLines(const std::shared_ptr<AnyMap>& context,
                    const std::vector<models::RecognizedLine>& lines) {
  if (context == nullptr) {
    return;
  }
  AnyArray entries;
  entries.reserve(lines.size());
  for (const auto& line : lines) {
    entries.emplace_back(AnyValue{lineToObject(line)});
  }
  context->setArray(std::string(stage_keys::kText), entries);
}

std::vector<models::RecognizedLine> readTextLines(const std::shared_ptr<AnyMap>& context) {
  std::vector<models::RecognizedLine> lines;
  if (context == nullptr || !context->isArray(std::string(stage_keys::kText))) {
    return lines;
  }

  const AnyValue value = context->getAny(std::string(stage_keys::kText));
  const auto* entries = std::get_if<AnyArray>(&value);
  if (entries == nullptr) {
    return lines;
  }

  lines.reserve(entries->size());
  for (const auto& entry : *entries) {
    const auto* object = std::get_if<AnyObject>(&entry);
    if (object == nullptr) {
      continue;
    }
    models::RecognizedLine line;
    const auto text = object->find("text");
    if (text == object->end()) {
      continue;
    }
    if (const auto* content = std::get_if<std::string>(&text->second); content != nullptr) {
      line.text = *content;
    }
    line.score = static_cast<float>(readNumber(*object, "score"));
    line.box.x0 = static_cast<float>(readNumber(*object, "x0"));
    line.box.y0 = static_cast<float>(readNumber(*object, "y0"));
    line.box.x1 = static_cast<float>(readNumber(*object, "x1"));
    line.box.y1 = static_cast<float>(readNumber(*object, "y1"));
    line.rotation = static_cast<std::int32_t>(readNumber(*object, "rotation"));
    lines.push_back(std::move(line));
  }
  return lines;
}

}  // namespace nitro_onnx::integration

#endif  // NITRO_ONNX_INTEGRATION_HAVE_ANYMAP
