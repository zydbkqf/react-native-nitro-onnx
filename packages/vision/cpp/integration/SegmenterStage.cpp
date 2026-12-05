#include "nitro_onnx/integration/segmenter_stage.hpp"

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

// `maskRow` is the only thing the JSON says about the mask: the bytes are in the
// `segments` payload. -1 means "this instance has none", which is also what a
// mask of a different size reports — a ragged set is not truncated to fit.
AnyObject segmentToObject(const models::Segmentation& segment, std::int64_t maskRow) {
  AnyObject object;
  object.reserve(9);
  object.emplace("classId", AnyValue{static_cast<std::int64_t>(segment.classId)});
  object.emplace("score", AnyValue{static_cast<double>(segment.score)});
  object.emplace("x0", AnyValue{static_cast<double>(segment.box.x0)});
  object.emplace("y0", AnyValue{static_cast<double>(segment.box.y0)});
  object.emplace("x1", AnyValue{static_cast<double>(segment.box.x1)});
  object.emplace("y1", AnyValue{static_cast<double>(segment.box.y1)});
  object.emplace("width", AnyValue{static_cast<std::int64_t>(segment.width)});
  object.emplace("height", AnyValue{static_cast<std::int64_t>(segment.height)});
  object.emplace("maskRow", AnyValue{maskRow});
  return object;
}

}  // namespace

SegmenterStage::SegmenterStage(std::shared_ptr<ISegmenterBackend> backend): backend_(std::move(backend)) {}

core::NativeStatus SegmenterStage::run(const std::shared_ptr<vision::NativeImage>& image,
                                       const std::shared_ptr<AnyMap>& context,
                                       vision::IPayloadSink* sink) {
  if (backend_ == nullptr) {
    return core::NativeError{core::Error::Code::InvalidArgument, "segmenter stage has no backend"};
  }
  if (image == nullptr) {
    return core::NativeError{core::Error::Code::InvalidArgument,
                             "segmenter stage got a null image"};
  }
  if (context == nullptr) {
    return core::NativeError{core::Error::Code::InvalidArgument,
                             "segmenter stage got a null context"};
  }

  core::NativeResult<std::vector<models::Segmentation>> result = backend_->segment(image);
  if (const auto* error = std::get_if<core::NativeError>(&result); error != nullptr) {
    return *error;
  }

  writeSegments(context, sink, std::get<std::vector<models::Segmentation>>(result));
  return std::monostate{};
}

void writeSegments(const std::shared_ptr<AnyMap>& context,
                   vision::IPayloadSink* sink,
                   const std::vector<models::Segmentation>& segments) {
  if (context == nullptr) {
    return;
  }

  // A mask's length is `width * height` and the payload has one `dims` for all
  // rows, so the first usable mask sets the shape and any other size drops to -1.
  vision::TensorBlob blob;
  blob.key = std::string(stage_keys::kSegments);
  blob.kind = vision::TensorKind::Uint8;
  std::uint32_t dims = 0;

  AnyArray entries;
  entries.reserve(segments.size());
  for (const auto& segment : segments) {
    std::int64_t maskRow = -1;
    std::uint32_t maskSize = 0;
    if (segment.width > 0 && segment.height > 0) {
      maskSize = static_cast<std::uint32_t>(segment.width) * static_cast<std::uint32_t>(segment.height);
    }
    if (sink != nullptr && maskSize != 0 && segment.mask.size() == maskSize) {
      if (dims == 0) {
        dims = maskSize;
      }
      if (maskSize == dims) {
        maskRow = static_cast<std::int64_t>(blob.rows);
        ++blob.rows;
        blob.bytes.insert(blob.bytes.end(), segment.mask.begin(), segment.mask.end());
      }
    }
    entries.emplace_back(AnyValue{segmentToObject(segment, maskRow)});
  }
  context->setArray(std::string(stage_keys::kSegments), entries);

  // "Nothing segmented" is a normal frame and produces no payload at all.
  if (blob.rows != 0 && sink != nullptr) {
    blob.dims = dims;
    sink->write(std::move(blob));
  }
}

std::vector<models::Segmentation> readSegments(const std::shared_ptr<AnyMap>& context) {
  std::vector<models::Segmentation> segments;
  if (context == nullptr || !context->isArray(std::string(stage_keys::kSegments))) {
    return segments;
  }

  const AnyValue value = context->getAny(std::string(stage_keys::kSegments));
  const auto* entries = std::get_if<AnyArray>(&value);
  if (entries == nullptr) {
    return segments;
  }

  // Geometry only: masks are in the payload, and rebuilding them here would undo
  // the reason the payload exists. `mask` stays empty on purpose.
  segments.reserve(entries->size());
  for (const auto& entry : *entries) {
    const auto* object = std::get_if<AnyObject>(&entry);
    if (object == nullptr) {
      continue;
    }
    models::Segmentation segment;
    segment.classId = static_cast<std::int32_t>(readNumber(*object, "classId", -1));
    segment.score = static_cast<float>(readNumber(*object, "score"));
    segment.box.x0 = static_cast<float>(readNumber(*object, "x0"));
    segment.box.y0 = static_cast<float>(readNumber(*object, "y0"));
    segment.box.x1 = static_cast<float>(readNumber(*object, "x1"));
    segment.box.y1 = static_cast<float>(readNumber(*object, "y1"));
    segment.width = static_cast<std::int32_t>(readNumber(*object, "width"));
    segment.height = static_cast<std::int32_t>(readNumber(*object, "height"));
    if (segment.width <= 0 || segment.height <= 0) {
      continue;
    }
    segments.push_back(std::move(segment));
  }
  return segments;
}

}  // namespace nitro_onnx::integration

#endif  // NITRO_ONNX_INTEGRATION_HAVE_ANYMAP
