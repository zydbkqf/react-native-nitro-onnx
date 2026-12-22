#include "assets/json.hpp"

#include <algorithm>
#include <cstdlib>
#include <cmath>
#include <limits>

#include "TabularErrors.hpp"

namespace nitro::onnx::tabular::assets {

namespace {

constexpr int kMaxDepth = 64;

[[noreturn]] void fail(std::string_view what, std::size_t offset, const std::string& message) {
  throw TabularException(TabularErrorCode::ConfigInvalid,
                      std::string(what) + " at offset " + std::to_string(offset) + ": " + message);
}

void appendUtf8(std::string& out, std::uint32_t codePoint) {
  if (codePoint <= 0x7F) {
    out.push_back(static_cast<char>(codePoint));
  } else if (codePoint <= 0x7FF) {
    out.push_back(static_cast<char>(0xC0 | (codePoint >> 6)));
    out.push_back(static_cast<char>(0x80 | (codePoint & 0x3F)));
  } else if (codePoint <= 0xFFFF) {
    out.push_back(static_cast<char>(0xE0 | (codePoint >> 12)));
    out.push_back(static_cast<char>(0x80 | ((codePoint >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (codePoint & 0x3F)));
  } else {
    out.push_back(static_cast<char>(0xF0 | (codePoint >> 18)));
    out.push_back(static_cast<char>(0x80 | ((codePoint >> 12) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | ((codePoint >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (codePoint & 0x3F)));
  }
}

// Rejects overlong forms, surrogates and values past U+10FFFF. A decoded string
// that is not valid UTF-8 would break every consumer downstream, and the check
// is cheaper here than a debugging session on a device.
bool isValidUtf8(std::string_view text) {
  std::size_t index = 0;
  while (index < text.size()) {
    const auto lead = static_cast<unsigned char>(text[index]);
    std::size_t extra = 0;
    std::uint32_t codePoint = 0;
    if (lead <= 0x7F) {
      index += 1;
      continue;
    }
    if ((lead & 0xE0) == 0xC0) {
      extra = 1;
      codePoint = lead & 0x1F;
    } else if ((lead & 0xF0) == 0xE0) {
      extra = 2;
      codePoint = lead & 0x0F;
    } else if ((lead & 0xF8) == 0xF0) {
      extra = 3;
      codePoint = lead & 0x07;
    } else {
      return false;
    }
    if (index + extra >= text.size()) return false;
    for (std::size_t offset = 1; offset <= extra; ++offset) {
      const auto next = static_cast<unsigned char>(text[index + offset]);
      if ((next & 0xC0) != 0x80) return false;
      codePoint = (codePoint << 6) | (next & 0x3F);
    }
    if ((extra == 1 && codePoint < 0x80) || (extra == 2 && codePoint < 0x800) ||
        (extra == 3 && codePoint < 0x10000)) {
      return false;
    }
    if (codePoint > 0x10FFFF || (codePoint >= 0xD800 && codePoint <= 0xDFFF)) return false;
    index += extra + 1;
  }
  return true;
}

}  // namespace

class JsonParser {
 public:
  JsonParser(std::string_view source, std::string_view what) : source_(source), what_(what) {}

  JsonValue parseDocument() {
    skipWhitespace();
    JsonValue value = parseValue(0);
    skipWhitespace();
    if (index_ != source_.size()) fail(what_, index_, "trailing content after the document");
    return value;
  }

 private:
  void skipWhitespace() {
    while (index_ < source_.size()) {
      const char c = source_[index_];
      if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
        ++index_;
      } else {
        break;
      }
    }
  }

  char peek() const { return index_ < source_.size() ? source_[index_] : '\0'; }

  JsonValue parseValue(int depth) {
    if (depth > kMaxDepth) fail(what_, index_, "nesting deeper than 64 levels");
    switch (peek()) {
      case '{':
        return parseObject(depth);
      case '[':
        return parseArray(depth);
      case '"':
        return parseStringValue();
      case 't':
        return parseLiteral("true", true);
      case 'f':
        return parseLiteral("false", false);
      case 'n': {
        expectLiteral("null");
        return JsonValue();
      }
      default:
        return parseNumber();
    }
  }

  JsonValue parseLiteral(const char* literal, bool value) {
    expectLiteral(literal);
    JsonValue result;
    result.type_ = JsonValue::Type::Bool;
    result.bool_ = value;
    return result;
  }

  void expectLiteral(const char* literal) {
    const std::string_view expected(literal);
    if (source_.substr(index_, expected.size()) != expected) {
      fail(what_, index_, std::string("expected ") + literal);
    }
    index_ += expected.size();
  }

  JsonValue parseNumber() {
    const std::size_t start = index_;
    if (peek() == '-') ++index_;
    if (!isDigit(peek())) fail(what_, index_, "number has no integer part");
    if (peek() == '0') {
      // RFC 8259: a leading zero must not be followed by another digit.
      ++index_;
      if (isDigit(peek())) fail(what_, index_, "number has a leading zero");
    } else {
      while (isDigit(peek())) ++index_;
    }
    if (peek() == '.') {
      ++index_;
      if (!isDigit(peek())) fail(what_, index_, "number has no digits after the decimal point");
      while (isDigit(peek())) ++index_;
    }
    if (peek() == 'e' || peek() == 'E') {
      ++index_;
      if (peek() == '+' || peek() == '-') ++index_;
      if (!isDigit(peek())) fail(what_, index_, "number has no digits in the exponent");
      while (isDigit(peek())) ++index_;
    }
    JsonValue result;
    result.type_ = JsonValue::Type::Number;
    result.text_ = std::string(source_.substr(start, index_ - start));
    return result;
  }

  static bool isDigit(char c) { return c >= '0' && c <= '9'; }

  JsonValue parseStringValue() {
    JsonValue result;
    result.type_ = JsonValue::Type::String;
    result.text_ = parseString();
    return result;
  }

  std::string parseString() {
    if (peek() != '"') fail(what_, index_, "expected a string");
    ++index_;
    std::string out;
    while (true) {
      if (index_ >= source_.size()) fail(what_, index_, "unterminated string");
      const char c = source_[index_];
      if (c == '"') {
        ++index_;
        break;
      }
      if (static_cast<unsigned char>(c) < 0x20) {
        fail(what_, index_, "raw control character in a string");
      }
      if (c != '\\') {
        out.push_back(c);
        ++index_;
        continue;
      }
      ++index_;
      if (index_ >= source_.size()) fail(what_, index_, "unterminated escape");
      const char escape = source_[index_++];
      switch (escape) {
        case '"':
          out.push_back('"');
          break;
        case '\\':
          out.push_back('\\');
          break;
        case '/':
          out.push_back('/');
          break;
        case 'b':
          out.push_back('\b');
          break;
        case 'f':
          out.push_back('\f');
          break;
        case 'n':
          out.push_back('\n');
          break;
        case 'r':
          out.push_back('\r');
          break;
        case 't':
          out.push_back('\t');
          break;
        case 'u': {
          std::uint32_t codePoint = parseHex4();
          if (codePoint >= 0xD800 && codePoint <= 0xDBFF) {
            if (source_.substr(index_, 2) != "\\u") {
              fail(what_, index_, "high surrogate without a following low surrogate");
            }
            index_ += 2;
            const std::uint32_t low = parseHex4();
            if (low < 0xDC00 || low > 0xDFFF) {
              fail(what_, index_, "high surrogate followed by a non-surrogate escape");
            }
            codePoint = 0x10000 + ((codePoint - 0xD800) << 10) + (low - 0xDC00);
          } else if (codePoint >= 0xDC00 && codePoint <= 0xDFFF) {
            fail(what_, index_, "lone low surrogate");
          }
          appendUtf8(out, codePoint);
          break;
        }
        default:
          fail(what_, index_, std::string("unknown escape \\") + escape);
      }
    }
    if (!isValidUtf8(out)) fail(what_, index_, "string is not valid UTF-8 after unescaping");
    return out;
  }

  std::uint32_t parseHex4() {
    if (index_ + 4 > source_.size()) fail(what_, index_, "truncated \\u escape");
    std::uint32_t value = 0;
    for (int digit = 0; digit < 4; ++digit) {
      const char c = source_[index_ + digit];
      value <<= 4;
      if (c >= '0' && c <= '9') {
        value |= static_cast<std::uint32_t>(c - '0');
      } else if (c >= 'a' && c <= 'f') {
        value |= static_cast<std::uint32_t>(c - 'a' + 10);
      } else if (c >= 'A' && c <= 'F') {
        value |= static_cast<std::uint32_t>(c - 'A' + 10);
      } else {
        fail(what_, index_ + digit, "non-hex digit in \\u escape");
      }
    }
    index_ += 4;
    return value;
  }

  JsonValue parseArray(int depth) {
    ++index_;  // '['
    JsonValue result;
    result.type_ = JsonValue::Type::Array;
    skipWhitespace();
    if (peek() == ']') {
      ++index_;
      return result;
    }
    while (true) {
      skipWhitespace();
      result.items_.push_back(parseValue(depth + 1));
      skipWhitespace();
      if (peek() == ',') {
        ++index_;
        skipWhitespace();
        if (peek() == ']') fail(what_, index_, "trailing comma in an array");
        continue;
      }
      if (peek() == ']') {
        ++index_;
        return result;
      }
      fail(what_, index_, "expected ',' or ']'");
    }
  }

  JsonValue parseObject(int depth) {
    ++index_;  // '{'
    JsonValue result;
    result.type_ = JsonValue::Type::Object;
    skipWhitespace();
    if (peek() == '}') {
      ++index_;
      return result;
    }
    while (true) {
      skipWhitespace();
      std::string key = parseString();
      skipWhitespace();
      if (peek() != ':') fail(what_, index_, "expected ':' after an object key");
      ++index_;
      skipWhitespace();
      // A duplicate key has no canonical meaning (RFC 8785 leaves it undefined),
      // so the two sides could disagree about which value counts.
      for (const auto& member : result.members_) {
        if (member.first == key) fail(what_, index_, "duplicate key \"" + key + "\"");
      }
      result.members_.emplace_back(std::move(key), parseValue(depth + 1));
      skipWhitespace();
      if (peek() == ',') {
        ++index_;
        skipWhitespace();
        if (peek() == '}') fail(what_, index_, "trailing comma in an object");
        continue;
      }
      if (peek() == '}') {
        ++index_;
        return result;
      }
      fail(what_, index_, "expected ',' or '}'");
    }
  }

  std::string_view source_;
  std::string_view what_;
  std::size_t index_ = 0;
};

JsonValue parseJson(std::string_view source, std::string_view what) {
  return JsonParser(source, what).parseDocument();
}

const JsonValue* JsonValue::find(std::string_view key) const {
  for (const auto& member : members_) {
    if (member.first == key) return &member.second;
  }
  return nullptr;
}

const std::string& JsonValue::string() const {
  if (type_ != Type::String) throw TabularException(TabularErrorCode::ConfigInvalid, "json: not a string");
  return text_;
}

bool JsonValue::boolean() const {
  if (type_ != Type::Bool) throw TabularException(TabularErrorCode::ConfigInvalid, "json: not a boolean");
  return bool_;
}

const std::string& JsonValue::numberText() const {
  if (type_ != Type::Number) throw TabularException(TabularErrorCode::ConfigInvalid, "json: not a number");
  return text_;
}

double JsonValue::number() const {
  if (type_ != Type::Number) throw TabularException(TabularErrorCode::ConfigInvalid, "json: not a number");
  const char* start = text_.c_str();
  char* end = nullptr;
  const double value = std::strtod(start, &end);
  if (end == start || *end != '\0') {
    throw TabularException(TabularErrorCode::ConfigInvalid, "json: \"" + text_ + "\" is not a number");
  }
  if (!std::isfinite(value)) {
    throw TabularException(TabularErrorCode::ConfigInvalid, "json: \"" + text_ + "\" is not finite");
  }
  return value;
}

std::uint64_t JsonValue::uint64() const {
  if (type_ != Type::Number) throw TabularException(TabularErrorCode::ConfigInvalid, "json: not a number");
  if (text_.empty() || text_.size() > 20) {
    throw TabularException(TabularErrorCode::ConfigInvalid, "json: \"" + text_ + "\" is not an unsigned 64-bit integer");
  }
  std::uint64_t value = 0;
  for (const char c : text_) {
    if (c < '0' || c > '9') {
      throw TabularException(TabularErrorCode::ConfigInvalid, "json: \"" + text_ + "\" is not an unsigned 64-bit integer");
    }
    const auto digit = static_cast<std::uint64_t>(c - '0');
    if (value > (std::numeric_limits<std::uint64_t>::max() - digit) / 10) {
      throw TabularException(TabularErrorCode::ConfigInvalid, "json: \"" + text_ + "\" overflows 64 bits");
    }
    value = value * 10 + digit;
  }
  return value;
}

}  // namespace nitro::onnx::tabular::assets