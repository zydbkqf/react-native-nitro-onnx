#include "nitro_onnx/vision_camera/pipeline_frame.hpp"

#include <NitroModules/AnyMap.hpp>
#include <nitro_onnx/integration/overlay.hpp>

#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

#include "nitro_onnx/vision_camera/context_binary.hpp"
#include "nitro_onnx/vision_camera/pipeline_json.hpp"

namespace nitro_onnx::vision_camera {
namespace {

using margelo::nitro::AnyMap;

// The same little-endian discipline as the context payload: the bytes have to
// mean one thing on a phone and another on a desktop, so no struct is memcpy'd.
void putU8(std::vector<std::uint8_t>& out, std::uint8_t value) { out.push_back(value); }

void putU16(std::vector<std::uint8_t>& out, std::uint16_t value) {
  out.push_back(static_cast<std::uint8_t>(value & 0xFF));
  out.push_back(static_cast<std::uint8_t>((value >> 8) & 0xFF));
}

void putU32(std::vector<std::uint8_t>& out, std::uint32_t value) {
  for (int shift = 0; shift < 32; shift += 8) {
    out.push_back(static_cast<std::uint8_t>((value >> shift) & 0xFF));
  }
}

void putI32(std::vector<std::uint8_t>& out, std::int32_t value) {
  putU32(out, static_cast<std::uint32_t>(value));
}

void putU64(std::vector<std::uint8_t>& out, std::uint64_t value) {
  for (int shift = 0; shift < 64; shift += 8) {
    out.push_back(static_cast<std::uint8_t>((value >> shift) & 0xFF));
  }
}

void putF32(std::vector<std::uint8_t>& out, float value) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  putU32(out, bits);
}

enum Dtype : std::uint8_t {
  Uint8 = 1,
  Float32 = 2,
  Context = 3,
  Overlay = 4,
  Json = 5,
  Utf8 = 6,
};

// Section kinds are fixed at the front of the key table, so a reader indexes
// them by position and the keys are only there for a human reading a hex dump.
const char* const kFixedKeys[] = {"__overlay", "__context", "__meta", "__error"};

struct Section {
  std::uint16_t keyIndex = 0;
  std::uint8_t dtype = Uint8;
  std::uint32_t rows = 0;
  std::uint32_t dims = 0;
  std::vector<std::uint8_t> bytes;
};

// Overlay primitives in source pixels. Kind is an ordinal here, not a name: the
// renderer has a fixed set of shapes, and a string per primitive is exactly the
// cost this buffer exists to remove.
std::vector<std::uint8_t> encodeOverlay(const std::shared_ptr<AnyMap>& context) {
  std::vector<std::uint8_t> out;
  const auto primitives = ::nitro_onnx::integration::overlay::describe(context);
  out.reserve(4 + primitives.size() * 12);
  putU32(out, static_cast<std::uint32_t>(primitives.size()));
  for (const auto& primitive : primitives) {
    putU8(out, static_cast<std::uint8_t>(primitive.kind));
    putU8(out, 0);
    putI32(out, primitive.classId);
    putF32(out, primitive.score);
    putU16(out, static_cast<std::uint16_t>(primitive.points.size()));
    for (const float point : primitive.points) putF32(out, point);
  }
  return out;
}

// Context keys that stay small. `text` and `detections` ride the record stream
// and `imageWidth`/`imageHeight` sit in the header, so dropping them here is what
// keeps a frame with 50 OCR lines from carrying them twice.
std::shared_ptr<AnyMap> prunedContext(const std::shared_ptr<AnyMap>& context) {
  auto pruned = AnyMap::make();
  if (context == nullptr) return pruned;
  const auto& hot = contextHotKeys();
  for (const auto& [key, value] : context->getMap()) {
    if (key == "imageWidth" || key == "imageHeight") continue;
    if (std::find(hot.begin(), hot.end(), key) != hot.end()) continue;
    pruned->setAny(key, value);
  }
  return pruned;
}

std::uint32_t intFromContext(const std::shared_ptr<AnyMap>& context, const char* key) {
  if (context == nullptr) return 0;
  const auto& map = context->getMap();
  const auto it = map.find(key);
  if (it == map.end()) return 0;
  if (const auto* value = std::get_if<std::int64_t>(&it->second); value != nullptr) {
    return *value > 0 ? static_cast<std::uint32_t>(*value) : 0;
  }
  if (const auto* value = std::get_if<double>(&it->second); value != nullptr) {
    return *value > 0.0 ? static_cast<std::uint32_t>(*value) : 0;
  }
  return 0;
}

}  // namespace

std::vector<std::uint8_t> pipelineFrameBinary(const PipelineOutcome& outcome,
                                              std::uint64_t sequence,
                                              std::uint64_t timestampNs) {
  // Overlay reads the unfiltered context: whether the preview can draw must not
  // depend on which keys a stage declared as outputs.
  const std::shared_ptr<AnyMap>& drawn =
      outcome.overlayContext != nullptr ? outcome.overlayContext : outcome.context;

  std::vector<Section> sections;
  sections.reserve(4 + outcome.payloads.size());

  Section overlay;
  overlay.keyIndex = 0;
  overlay.dtype = Overlay;
  overlay.bytes = encodeOverlay(drawn);
  sections.push_back(std::move(overlay));

  Section context;
  context.keyIndex = 1;
  context.dtype = Context;
  context.bytes = encodeContextPayload(outcome.context);
  sections.push_back(std::move(context));

  Section meta;
  meta.keyIndex = 2;
  meta.dtype = Json;
  // The JSON writer handles the leftover scalars only. It never sees the hot
  // arrays, so this string stays at a few hundred bytes at worst.
  {
    const std::string json = pipelineJson(prunedContext(outcome.context));
    meta.bytes.assign(json.begin(), json.end());
  }
  sections.push_back(std::move(meta));

  // Only a frame that failed carries a message; an empty section would make a
  // reader treat "no message" and "empty message" as the same thing.
  if (!outcome.message.empty()) {
    Section error;
    error.keyIndex = 3;
    error.dtype = Utf8;
    error.bytes.assign(outcome.message.begin(), outcome.message.end());
    sections.push_back(std::move(error));
  }

  // The fixed sections are not always four: the error one is only there when a
  // frame failed, so payloads remember where they start instead of assuming
  // index 4.
  const std::size_t payloadStart = sections.size();
  for (const auto& payload : outcome.payloads) {
    Section section;
    section.dtype = payload.kind == vision::TensorKind::Uint8 ? Uint8 : Float32;
    section.rows = payload.rows;
    section.dims = payload.dims;
    if (section.dtype == Uint8) {
      section.bytes = payload.bytes;
    } else {
      section.bytes.resize(payload.values.size() * sizeof(float));
      if (!payload.values.empty()) {
        std::memcpy(section.bytes.data(), payload.values.data(), section.bytes.size());
      }
    }
    sections.push_back(std::move(section));
  }

  std::vector<std::string> keys{std::begin(kFixedKeys), std::end(kFixedKeys)};
  for (std::size_t index = 0; index < outcome.payloads.size(); ++index) {
    keys.push_back(outcome.payloads[index].key);
    sections[payloadStart + index].keyIndex = static_cast<std::uint16_t>(4 + index);
  }

  std::vector<std::uint8_t> out;
  out.reserve(96 + keys.size() * 16 + sections.size() * 18);
  out.insert(out.end(), {'N', 'X', 'R', 'F'});
  putU16(out, kPipelineFrameVersion);
  putU8(out, static_cast<std::uint8_t>(outcome.status));
  putU8(out, 0);
  putU64(out, sequence);
  putU64(out, timestampNs);
  putU64(out, outcome.elapsedNs);
  putU32(out, outcome.stageCount);
  putI32(out, outcome.stageIndex);
  // Code stays signed: -1 has to mean "no error" without a separate flag.
  putI32(out, outcome.status == PipelineStatus::StageFailed ? outcome.errorCode : -1);
  putU32(out, intFromContext(outcome.context, "imageWidth"));
  putU32(out, intFromContext(outcome.context, "imageHeight"));
  putU16(out, static_cast<std::uint16_t>(keys.size()));
  putU16(out, static_cast<std::uint16_t>(sections.size()));

  for (const auto& key : keys) {
    putU32(out, static_cast<std::uint32_t>(key.size()));
    out.insert(out.end(), key.begin(), key.end());
  }

  // Table first, then the blobs: an entry's offset is only meaningful once the
  // blob area starts, which is the end of the table.
  const std::size_t tableStart = out.size();
  out.resize(tableStart + sections.size() * 20, 0);
  const std::uint32_t blobStart = static_cast<std::uint32_t>(out.size());
  for (std::size_t index = 0; index < sections.size(); ++index) {
    const auto& section = sections[index];
    const std::size_t entry = tableStart + index * 20;
    out[entry + 0] = static_cast<std::uint8_t>(section.keyIndex & 0xFF);
    out[entry + 1] = static_cast<std::uint8_t>((section.keyIndex >> 8) & 0xFF);
    out[entry + 2] = section.dtype;
    out[entry + 3] = 0;
    // Pad against the absolute position, not against the blob area: the keys
    // before the table are arbitrary byte lengths ("mask" is 4 bytes, "segments"
    // is 8, a missing error section shifts everything again), so the blob area
    // can start unaligned and relative padding would leave the float blob at an
    // odd address. A typed array view cannot be created there, and a consumer
    // that has to copy the floats out defeats the point of one buffer. The
    // offset below picks up the padding, so readers never need to know about it.
    while ((out.size() % 4) != 0) out.push_back(0);

    std::vector<std::uint8_t> fields;
    fields.reserve(14);
    putU32(fields, section.rows);
    putU32(fields, section.dims);
    putU32(fields, static_cast<std::uint32_t>(out.size()) - blobStart);
    putU32(fields, static_cast<std::uint32_t>(section.bytes.size()));
    std::copy(fields.begin(), fields.end(), out.begin() + static_cast<std::ptrdiff_t>(entry + 4));
    out.insert(out.end(), section.bytes.begin(), section.bytes.end());
  }
  return out;
}

}  // namespace nitro_onnx::vision_camera
