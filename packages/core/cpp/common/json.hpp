#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "nitro_onnx/core/error.hpp"

namespace nitro_onnx::core {

// Internal-only JSON reader. Core parses only the ONNX Runtime profiling
// trace (an array of trace event objects); pulling a full JSON library in for
// it would add a dependency to every platform build. This is not a public API:
// it has no export annotation and lives under cpp/, so a later shared-library
// build does not expose these symbols to consumers.
//
// Strict where the trace producer is strict:
//   - duplicate object keys are rejected,
//   - lone surrogates in \u escapes are rejected,
//   - raw control characters inside strings are rejected,
//   - trailing content after the document is rejected.
// Every rejection carries the byte offset; a bare "invalid json" is not
// actionable when diagnosing a node-level partition.
class JsonValue {
 public:
  enum class Type { Null, Bool, Number, String, Array, Object };

  JsonValue() = default;

  Type type() const { return type_; }
  bool isNull() const { return type_ == Type::Null; }
  bool isObject() const { return type_ == Type::Object; }
  bool isArray() const { return type_ == Type::Array; }
  bool isBool() const { return type_ == Type::Bool; }
  bool isString() const { return type_ == Type::String; }
  bool isNumber() const { return type_ == Type::Number; }

  // Object access. `find` returns nullptr when the key is absent, which is the
  // only way to tell "missing" from "explicitly null".
  const JsonValue* find(std::string_view key) const;
  const std::vector<std::pair<std::string, JsonValue>>& members() const { return members_; }

  const std::vector<JsonValue>& items() const { return items_; }

  const std::string& string() const;
  bool boolean() const;
  // A number's source text, unparsed, so a large integer is not reformatted or
  // truncated by a double.
  const std::string& numberText() const;
  double number() const;

 private:
  friend class JsonParser;

  Type type_ = Type::Null;
  bool bool_ = false;
  std::string text_;
  std::vector<JsonValue> items_;
  std::vector<std::pair<std::string, JsonValue>> members_;
};

// Parses `source` as a JSON document. Throws Error(InvalidArgument) with the
// byte offset on any malformed input.
JsonValue parseJson(std::string_view source, std::string_view what);

}  // namespace nitro_onnx::core
