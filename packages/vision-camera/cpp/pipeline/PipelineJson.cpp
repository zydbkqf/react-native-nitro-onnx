#include "nitro_onnx/vision_camera/pipeline_json.hpp"

#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <variant>

#include <NitroModules/AnyMap.hpp>

#include "nitro_onnx/core/error.hpp"
#include "nitro_onnx/integration/overlay.hpp"

namespace nitro_onnx::vision_camera {
namespace {

using margelo::nitro::AnyArray;
using margelo::nitro::AnyObject;
using margelo::nitro::AnyValue;

void writeString(std::string& out, const std::string& text) {
  out.push_back('"');
  for (const char c : text) {
    switch (c) {
      case '"': out.append("\\\""); break;
      case '\\': out.append("\\\\"); break;
      case '\n': out.append("\\n"); break;
      case '\r': out.append("\\r"); break;
      case '\t': out.append("\\t"); break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          // Control characters have no short escape; JSON requires \u00XX.
          char buffer[7];
          std::snprintf(buffer, sizeof(buffer), "\\u%04x", static_cast<unsigned>(static_cast<unsigned char>(c)));
          out.append(buffer);
        } else {
          out.push_back(c);
        }
    }
  }
  out.push_back('"');
}

void writeNumber(std::string& out, double value) {
  if (!std::isfinite(value)) {
    // JSON has no NaN/Infinity. Null keeps the document parseable; a stage
    // producing one of these has a bug worth seeing, not hiding in a NaN literal.
    out.append("null");
    return;
  }
  // printf, not to_chars: Android's libc++ deletes the floating-point overloads
  // outright, so the portable spelling is the only one that compiles on both.
  char buffer[32];
  std::snprintf(buffer, sizeof(buffer), "%.17g", value);
  out.append(buffer);
}

void writeValue(std::string& out, const AnyValue& value);

void writeArray(std::string& out, const AnyArray& array) {
  out.push_back('[');
  bool first = true;
  for (const auto& item : array) {
    if (!first) out.push_back(',');
    first = false;
    writeValue(out, item);
  }
  out.push_back(']');
}

void writeObject(std::string& out, const AnyObject& object) {
  out.push_back('{');
  bool first = true;
  for (const auto& [key, item] : object) {
    if (!first) out.push_back(',');
    first = false;
    writeString(out, key);
    out.push_back(':');
    writeValue(out, item);
  }
  out.push_back('}');
}

void writeValue(std::string& out, const AnyValue& value) {
  if (std::holds_alternative<margelo::nitro::NullType>(value)) {
    out.append("null");
  } else if (const auto* flag = std::get_if<bool>(&value); flag != nullptr) {
    out.append(*flag ? "true" : "false");
  } else if (const auto* number = std::get_if<double>(&value); number != nullptr) {
    writeNumber(out, *number);
  } else if (const auto* integer = std::get_if<std::int64_t>(&value); integer != nullptr) {
    char buffer[24];
    const auto result = std::to_chars(buffer, buffer + sizeof(buffer), *integer);
    out.append(buffer, result.ptr);
  } else if (const auto* text = std::get_if<std::string>(&value); text != nullptr) {
    writeString(out, *text);
  } else if (const auto* array = std::get_if<AnyArray>(&value); array != nullptr) {
    writeArray(out, *array);
  } else if (const auto* object = std::get_if<AnyObject>(&value); object != nullptr) {
    writeObject(out, *object);
  } else {
    out.append("null");
  }
}

}  // namespace

std::string pipelineJson(const std::shared_ptr<margelo::nitro::AnyMap>& map) {
  std::string out;
  out.reserve(64);
  if (map != nullptr) {
    writeObject(out, map->getMap());
  } else {
    out.append("{}");
  }
  return out;
}

namespace {

// Recursive-descent over the subset of JSON that AnyMap can hold. No exceptions:
// every failure is `false`, and the caller keeps the map it was filling only if
// the whole document parsed.
class Reader final {
 public:
  explicit Reader(const std::string& text) : text_(text) {}

  // Context is shallow JS configuration, so a cap only has to stop the one case
  // that can hurt: a hostile or accidental deep document blowing the C++ stack
  // long before the value would be useful.
  static constexpr int kMaxDepth = 32;

  bool parseObject(AnyObject& out) {
    skipSpace();
    if (!expect('{')) return false;
    skipSpace();
    if (peek() == '}') {
      ++pos_;
      return true;
    }
    while (true) {
      skipSpace();
      std::string key;
      if (!parseString(key)) return false;
      skipSpace();
      if (!expect(':')) return false;
      skipSpace();
      AnyValue value;
      if (!parseValue(value)) return false;
      out.emplace(std::move(key), std::move(value));
      skipSpace();
      const char c = peek();
      if (c == ',') {
        ++pos_;
        continue;
      }
      return expect('}');
    }
  }

  // Only the top-level call checks this: a nested object ends long before the
  // document does.
  bool atEnd() {
    skipSpace();
    return pos_ == text_.size();
  }

 private:
  int depth_ = 0;

  char peek() const { return pos_ < text_.size() ? text_[pos_] : '\0'; }

  void skipSpace() {
    while (pos_ < text_.size()) {
      const char c = text_[pos_];
      if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
        ++pos_;
      } else {
        return;
      }
    }
  }

  bool expect(char c) {
    if (peek() != c) return false;
    ++pos_;
    return true;
  }

  bool parseValue(AnyValue& out) {
    switch (peek()) {
      case '{': {
        if (depth_ >= kMaxDepth) return false;
        ++depth_;
        AnyObject object;
        if (!parseObject(object)) return false;
        --depth_;
        out = std::move(object);
        return true;
      }
      case '[': {
        if (depth_ >= kMaxDepth) return false;
        ++depth_;
        AnyArray array;
        if (!parseArray(array)) return false;
        --depth_;
        out = std::move(array);
        return true;
      }
      case '"': {
        std::string text;
        if (!parseString(text)) return false;
        out = std::move(text);
        return true;
      }
      default:
        break;
    }
    if (parseLiteral("true")) {
      out = true;
      return true;
    }
    if (parseLiteral("false")) {
      out = false;
      return true;
    }
    if (parseLiteral("null")) {
      out = margelo::nitro::NullType{};
      return true;
    }
    return parseNumber(out);
  }

  bool parseArray(AnyArray& out) {
    if (!expect('[')) return false;
    skipSpace();
    if (peek() == ']') {
      ++pos_;
      return true;
    }
    while (true) {
      skipSpace();
      AnyValue value;
      if (!parseValue(value)) return false;
      out.push_back(std::move(value));
      skipSpace();
      const char c = peek();
      if (c == ',') {
        ++pos_;
        continue;
      }
      return expect(']');
    }
  }

  bool parseLiteral(const char* literal) {
    const std::size_t length = std::strlen(literal);
    if (text_.compare(pos_, length, literal) != 0) return false;
    pos_ += length;
    return true;
  }

  bool parseNumber(AnyValue& out) {
    const std::size_t start = pos_;
    if (peek() == '-') ++pos_;
    while (pos_ < text_.size() && isDigit(text_[pos_])) ++pos_;
    const bool negative = text_[start] == '-';
    std::size_t integerDigits = pos_ - start - (negative ? 1 : 0);
    if (integerDigits == 0) return false;

    bool floating = false;
    if (peek() == '.') {
      floating = true;
      ++pos_;
      const std::size_t fractionStart = pos_;
      while (pos_ < text_.size() && isDigit(text_[pos_])) ++pos_;
      if (pos_ == fractionStart) return false;
    }
    if (peek() == 'e' || peek() == 'E') {
      floating = true;
      ++pos_;
      if (peek() == '+' || peek() == '-') ++pos_;
      const std::size_t exponentStart = pos_;
      while (pos_ < text_.size() && isDigit(text_[pos_])) ++pos_;
      if (pos_ == exponentStart) return false;
    }

    const std::string token = text_.substr(start, pos_ - start);
    if (!floating) {
      std::int64_t integer = 0;
      const auto parsed = std::from_chars(token.data(), token.data() + token.size(), integer);
      // A literal beyond int64 (a JS safe-integer boundary crossing) keeps the
      // magnitude instead of failing the install.
      if (parsed.ec == std::errc{} && parsed.ptr == token.data() + token.size()) {
        out = integer;
        return true;
      }
    }
    // strtod, not from_chars: Android's libc++ deletes the double overload, so
    // only this spelling compiles for both platforms. It must consume every byte
    // of the token to count.
    char* stop = nullptr;
    const double number = std::strtod(token.c_str(), &stop);
    if (stop != token.c_str() + token.size()) return false;
    out = number;
    return true;
  }

  static bool isDigit(char c) { return c >= '0' && c <= '9'; }

  bool parseString(std::string& out) {
    if (!expect('"')) return false;
    out.clear();
    while (pos_ < text_.size()) {
      const char c = text_[pos_++];
      if (c == '"') return true;
      if (c != '\\') {
        out.push_back(c);
        continue;
      }
      if (pos_ >= text_.size()) return false;
      const char escape = text_[pos_++];
      switch (escape) {
        case '"': out.push_back('"'); break;
        case '\\': out.push_back('\\'); break;
        case '/': out.push_back('/'); break;
        case 'b': out.push_back('\b'); break;
        case 'f': out.push_back('\f'); break;
        case 'n': out.push_back('\n'); break;
        case 'r': out.push_back('\r'); break;
        case 't': out.push_back('\t'); break;
        case 'u': {
          std::uint32_t code = 0;
          if (!parseHex4(code)) return false;
          // Surrogates are combined into one code point so a string carrying an
          // emoji round-trips, instead of leaving two lone UTF-8 halves.
          if (code >= 0xD800 && code <= 0xDBFF) {
            if (pos_ + 1 >= text_.size() || text_[pos_] != '\\' || text_[pos_ + 1] != 'u') return false;
            pos_ += 2;
            std::uint32_t low = 0;
            if (!parseHex4(low)) return false;
            if (low < 0xDC00 || low > 0xDFFF) return false;
            code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00);
          } else if (code >= 0xDC00 && code <= 0xDFFF) {
            // A lone low surrogate would be encoded as three bytes that are not
            // valid UTF-8, and everything downstream assumes valid UTF-8.
            return false;
          }
          appendCodePoint(out, code);
          break;
        }
        default:
          return false;
      }
    }
    return false;
  }

  bool parseHex4(std::uint32_t& out) {
    if (pos_ + 4 > text_.size()) return false;
    out = 0;
    for (int i = 0; i < 4; ++i) {
      const char c = text_[pos_++];
      out <<= 4;
      if (c >= '0' && c <= '9') {
        out += static_cast<std::uint32_t>(c - '0');
      } else if (c >= 'a' && c <= 'f') {
        out += static_cast<std::uint32_t>(c - 'a' + 10);
      } else if (c >= 'A' && c <= 'F') {
        out += static_cast<std::uint32_t>(c - 'A' + 10);
      } else {
        return false;
      }
    }
    return true;
  }

  static void appendCodePoint(std::string& out, std::uint32_t code) {
    if (code < 0x80) {
      out.push_back(static_cast<char>(code));
    } else if (code < 0x800) {
      out.push_back(static_cast<char>(0xC0 | (code >> 6)));
      out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
    } else if (code < 0x10000) {
      out.push_back(static_cast<char>(0xE0 | (code >> 12)));
      out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
    } else {
      out.push_back(static_cast<char>(0xF0 | (code >> 18)));
      out.push_back(static_cast<char>(0x80 | ((code >> 12) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
    }
  }

  const std::string& text_;
  std::size_t pos_ = 0;
};

}  // namespace

std::shared_ptr<margelo::nitro::AnyMap> parsePipelineContext(const std::string& json) {
  AnyObject object;
  Reader reader(json);
  if (!reader.parseObject(object)) return nullptr;
  if (!reader.atEnd()) return nullptr;
  auto map = margelo::nitro::AnyMap::make(object.size());
  for (const auto& [key, value] : object) {
    map->setAny(key, value);
  }
  return map;
}

namespace {

const char* statusName(PipelineStatus status) {
  switch (status) {
    case PipelineStatus::Completed: return "completed";
    case PipelineStatus::NoPipeline: return "noPipeline";
    case PipelineStatus::StageMissing: return "stageMissing";
    case PipelineStatus::StageFailed: return "stageFailed";
    case PipelineStatus::FrameUnavailable: return "frameUnavailable";
  }
  return "unknown";
}

void appendUnsigned(std::string& out, std::uint64_t value) {
  char buffer[24];
  const auto result = std::to_chars(buffer, buffer + sizeof(buffer), value);
  out.append(buffer, result.ptr);
}

void appendSigned(std::string& out, std::int64_t value) {
  char buffer[24];
  const auto result = std::to_chars(buffer, buffer + sizeof(buffer), value);
  out.append(buffer, result.ptr);
}

void appendKey(std::string& out, const char* key) {
  out.push_back('"');
  out.append(key);
  out.append("\":");
}


// The overlay travels with the result so a preview can draw it without asking JS.
// Points stay in source pixels — the same space the stages wrote them in — and
// the view applies one matrix (cover + rotation + mirror) to all of them, so this
// side never needs to know the view's size.
void writeOverlay(std::string& out, const std::shared_ptr<margelo::nitro::AnyMap>& context) {
  const auto primitives = ::nitro_onnx::integration::overlay::describe(context);
  out.push_back('[');
  for (std::size_t index = 0; index < primitives.size(); ++index) {
    const auto& primitive = primitives[index];
    if (index != 0) out.push_back(',');
    out.push_back('{');
    appendKey(out, "kind");
    switch (primitive.kind) {
      case ::nitro_onnx::integration::overlay::Kind::Rect: writeString(out, "rect"); break;
      case ::nitro_onnx::integration::overlay::Kind::Polygon: writeString(out, "polygon"); break;
      case ::nitro_onnx::integration::overlay::Kind::Line: writeString(out, "line"); break;
      case ::nitro_onnx::integration::overlay::Kind::Point: writeString(out, "point"); break;
      case ::nitro_onnx::integration::overlay::Kind::Text: writeString(out, "text"); break;
    }
    out.push_back(',');
    appendKey(out, "points");
    out.push_back('[');
    for (std::size_t pointIndex = 0; pointIndex < primitive.points.size(); ++pointIndex) {
      if (pointIndex != 0) out.push_back(',');
      writeNumber(out, static_cast<double>(primitive.points[pointIndex]));
    }
    out.push_back(']');
    if (!primitive.text.empty()) {
      out.push_back(',');
      appendKey(out, "text");
      writeString(out, primitive.text);
    }
    out.push_back(',');
    appendKey(out, "score");
    writeNumber(out, static_cast<double>(primitive.score));
    out.push_back(',');
    appendKey(out, "classId");
    appendSigned(out, primitive.classId);
    if (primitive.rotation != 0) {
      out.push_back(',');
      appendKey(out, "rotation");
      writeNumber(out, static_cast<double>(primitive.rotation));
    }
    out.push_back('}');
  }
  out.push_back(']');
}

}  // namespace

std::string pipelineResultJson(const PipelineOutcome& outcome, std::uint64_t sequence,
                               std::uint64_t timestampNs) {
  std::string out;
  out.reserve(96);
  out.push_back('{');
  appendKey(out, "sequence");
  appendUnsigned(out, sequence);
  out.push_back(',');
  appendKey(out, "timestampNs");
  appendUnsigned(out, timestampNs);
  out.push_back(',');
  appendKey(out, "status");
  writeString(out, statusName(outcome.status));
  out.push_back(',');
  appendKey(out, "stageCount");
  appendUnsigned(out, outcome.stageCount);
  out.push_back(',');
  appendKey(out, "stageIndex");
  // Signed: -1 means "the frame did not stop at any stage". Unsigned would print
  // 18446744073709551615, which a JS consumer reads as a huge index, not as "none".
  appendSigned(out, outcome.stageIndex);
  out.push_back(',');
  appendKey(out, "elapsedNs");
  appendUnsigned(out, outcome.elapsedNs);
  out.push_back(',');
  appendKey(out, "context");
  writeObject(out, outcome.context != nullptr ? outcome.context->getMap() : AnyObject{});
  out.push_back(',');
  // Names only, no shapes: the payloads themselves carry `{key, rows, dims}`.
  // Listing keys here keeps the JSON self-describing for a consumer that only
  // reads it — "this frame produced an embedding" — without repeating bytes.
  appendKey(out, "payloadKeys");
  out.push_back('[');
  for (std::size_t index = 0; index < outcome.payloads.size(); ++index) {
    if (index != 0) out.push_back(',');
    writeString(out, outcome.payloads[index].key);
  }
  out.push_back(']');
  out.push_back(',');
  appendKey(out, "overlay");
  writeOverlay(out, outcome.overlayContext != nullptr ? outcome.overlayContext : outcome.context);
  if (outcome.status == PipelineStatus::StageFailed || outcome.status == PipelineStatus::StageMissing) {
    out.push_back(',');
    appendKey(out, "error");
    out.push_back('{');
    // The name, not the number: JS reading `code === 4` would silently break
    // whenever the enum gains a value in the middle. `Error::Code` values travel
    // as the same int they were cast from (PipelineRunner), so the round trip is
    // exact and an out-of-range value degrades to "Unknown".
    appendKey(out, "code");
    writeString(out, core::toString(static_cast<core::Error::Code>(outcome.errorCode)));
    out.push_back(',');
    appendKey(out, "message");
    writeString(out, outcome.message);
    out.push_back('}');
  }
  out.push_back('}');
  return out;
}

}  // namespace nitro_onnx::vision_camera
