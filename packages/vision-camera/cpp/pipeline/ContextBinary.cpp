#include "nitro_onnx/vision_camera/context_binary.hpp"

#include <NitroModules/AnyMap.hpp>

#include <algorithm>
#include <cstring>
#include <string>

namespace nitro_onnx::vision_camera {
namespace {

using margelo::nitro::AnyArray;
using margelo::nitro::AnyObject;
using margelo::nitro::AnyValue;

// Little-endian by construction: the same bytes have to mean the same thing on
// a phone and on a desktop, and a `memcpy`-of-a-struct encoding would silently
// differ between them.
void putU32(std::vector<std::uint8_t>& out, std::uint32_t value) {
  out.push_back(static_cast<std::uint8_t>(value & 0xFF));
  out.push_back(static_cast<std::uint8_t>((value >> 8) & 0xFF));
  out.push_back(static_cast<std::uint8_t>((value >> 16) & 0xFF));
  out.push_back(static_cast<std::uint8_t>((value >> 24) & 0xFF));
}

void putI32(std::vector<std::uint8_t>& out, std::int32_t value) {
  putU32(out, static_cast<std::uint32_t>(value));
}

void putF32(std::vector<std::uint8_t>& out, float value) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  putU32(out, bits);
}

void putU16(std::vector<std::uint8_t>& out, std::uint16_t value) {
  out.push_back(static_cast<std::uint8_t>(value & 0xFF));
  out.push_back(static_cast<std::uint8_t>((value >> 8) & 0xFF));
}

void putU8(std::vector<std::uint8_t>& out, std::uint8_t value) { out.push_back(value); }

void putBytes(std::vector<std::uint8_t>& out, const std::string& text) {
  putU32(out, static_cast<std::uint32_t>(text.size()));
  out.insert(out.end(), text.begin(), text.end());
}

double readNumber(const AnyObject& object, const char* key, double fallback = 0.0) {
  const auto it = object.find(key);
  if (it == object.end()) return fallback;
  if (const auto* value = std::get_if<double>(&it->second); value != nullptr) return *value;
  if (const auto* value = std::get_if<std::int64_t>(&it->second); value != nullptr) {
    return static_cast<double>(*value);
  }
  return fallback;
}

std::string readString(const AnyObject& object, const char* key) {
  const auto it = object.find(key);
  if (it == object.end()) return {};
  if (const auto* value = std::get_if<std::string>(&it->second); value != nullptr) return *value;
  return {};
}

const AnyArray* readArray(const std::shared_ptr<margelo::nitro::AnyMap>& context, const char* key) {
  if (context == nullptr) return nullptr;
  // Read through the map's own storage, not through `getAny()`: that returns a
  // copy, so a pointer into it would dangle the moment the temporary dies.
  const auto& object = context->getMap();
  const auto it = object.find(key);
  if (it == object.end()) return nullptr;
  return std::get_if<AnyArray>(&it->second);
}

}  // namespace

const std::vector<std::string>& contextHotKeys() {
  static const std::vector<std::string> keys{"text", "detections"};
  return keys;
}

std::vector<std::uint8_t> encodeContextPayload(
    const std::shared_ptr<margelo::nitro::AnyMap>& context) {
  std::vector<std::uint8_t> out;
  // A frame with neither array still produces the four header bytes plus two
  // zero counts, so a reader always finds a well-formed buffer.
  out.reserve(64);
  out.insert(out.end(), {'N', 'X', 'C', 'B'});
  putU16(out, kContextPayloadVersion);
  putU16(out, 0);

  const AnyArray* lines = readArray(context, "text");
  if (lines == nullptr) {
    putU32(out, 0);
  } else {
    putU32(out, static_cast<std::uint32_t>(lines->size()));
    for (const auto& entry : *lines) {
      const auto* object = std::get_if<AnyObject>(&entry);
      if (object == nullptr) {
        // A malformed entry would desync the reader; keep the count honest by
        // writing an empty, zero-score record instead of skipping silently.
        putBytes(out, {});
        for (int i = 0; i < 5; ++i) putF32(out, 0.0F);
        continue;
      }
      putBytes(out, readString(*object, "text"));
      putF32(out, static_cast<float>(readNumber(*object, "score")));
      putF32(out, static_cast<float>(readNumber(*object, "x0")));
      putF32(out, static_cast<float>(readNumber(*object, "y0")));
      putF32(out, static_cast<float>(readNumber(*object, "x1")));
      putF32(out, static_cast<float>(readNumber(*object, "y1")));
    }
  }

  const AnyArray* detections = readArray(context, "detections");
  if (detections == nullptr) {
    putU32(out, 0);
  } else {
    putU32(out, static_cast<std::uint32_t>(detections->size()));
    for (const auto& entry : *detections) {
      const auto* object = std::get_if<AnyObject>(&entry);
      if (object == nullptr) {
        putI32(out, -1);
        for (int i = 0; i < 5; ++i) putF32(out, 0.0F);
        putU8(out, 0);
        putU32(out, 0);
        continue;
      }
      putI32(out, static_cast<std::int32_t>(readNumber(*object, "classId", -1.0)));
      putF32(out, static_cast<float>(readNumber(*object, "score")));
      putF32(out, static_cast<float>(readNumber(*object, "x0")));
      putF32(out, static_cast<float>(readNumber(*object, "y0")));
      putF32(out, static_cast<float>(readNumber(*object, "x1")));
      putF32(out, static_cast<float>(readNumber(*object, "y1")));

      // A quad is optional per detection (paddle-db writes corners, yolo does
      // not), so a presence byte keeps the record self-describing.
      const auto quad = object->find("quad");
      const auto* quadArray = quad == object->end() ? nullptr : std::get_if<AnyArray>(&quad->second);
      if (quadArray == nullptr || quadArray->size() < 8) {
        putU8(out, 0);
      } else {
        putU8(out, 1);
        for (std::size_t i = 0; i < 8; ++i) {
          // Quad corners come from a detector's context, so they may be doubles
          // or the int64 that JSON parsing produces for a whole number. Reading
          // only the double arm wrote 0 for every integer corner.
          const auto& element = (*quadArray)[i];
          double value = 0.0;
          if (const auto* number = std::get_if<double>(&element); number != nullptr) {
            value = *number;
          } else if (const auto* integer = std::get_if<std::int64_t>(&element); integer != nullptr) {
            value = static_cast<double>(*integer);
          }
          putF32(out, static_cast<float>(value));
        }
      }

      const auto keypoints = object->find("keypoints");
      const auto* pointsArray =
          keypoints == object->end() ? nullptr : std::get_if<AnyArray>(&keypoints->second);
      if (pointsArray == nullptr) {
        putU32(out, 0);
      } else {
        putU32(out, static_cast<std::uint32_t>(pointsArray->size()));
        for (const auto& point : *pointsArray) {
          const auto* pointObject = std::get_if<AnyObject>(&point);
          if (pointObject == nullptr) {
            putF32(out, 0.0F);
            putF32(out, 0.0F);
            putF32(out, 0.0F);
            continue;
          }
          putF32(out, static_cast<float>(readNumber(*pointObject, "x")));
          putF32(out, static_cast<float>(readNumber(*pointObject, "y")));
          putF32(out, static_cast<float>(readNumber(*pointObject, "score")));
        }
      }
    }
  }
  return out;
}

}  // namespace nitro_onnx::vision_camera
