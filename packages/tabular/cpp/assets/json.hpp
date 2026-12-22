#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace nitro::onnx::tabular::assets {

// A deliberately small JSON reader, because the asset manifest is the only JSON
// the runtime ever parses and pulling a full library in for it would add a
// dependency to every platform build.
//
// Strict in the same places the generator is strict, so a manifest that passes
// `gen-assets-manifest` cannot fail here for a reason the JS side allowed:
//   - duplicate object keys are rejected (JCS has no meaning for them),
//   - lone surrogates in \u escapes are rejected (RFC 8785 §3.2.2.2),
//   - raw control characters inside strings are rejected,
//   - trailing content after the document is rejected.
// Every rejection carries the byte offset; "manifest is invalid" alone is
// unactionable when the file is generated.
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
  // only way to tell "missing" from "explicitly null" - required fields need the
  // former, optional ones the latter.
  const JsonValue* find(std::string_view key) const;
  const std::vector<std::pair<std::string, JsonValue>>& members() const { return members_; }

  const std::vector<JsonValue>& items() const { return items_; }
  const std::string& string() const;
  bool boolean() const;
  // A number's source text, unparsed. Callers that only need to reproduce the
  // literal (unit attributes are flattened to `name=value`) must not go through
  // a double, which would reformat `512` as `512.0` on one platform and `512`
  // on another.
  const std::string& numberText() const;

  // Integers only: the manifest stores byte counts, and a double that happens to
  // print as an integer is not the same thing. Rejects fractions, exponents,
  // signs and values above 2^63-1 instead of silently truncating.
  std::uint64_t uint64() const;

  // Floating-point value for transform / binding parameters. Rejects NaN and
  // Infinity literals: a non-finite parameter cannot reach the model (§11.3).
  double number() const;

 private:
  friend class JsonParser;

  Type type_ = Type::Null;
  bool bool_ = false;
  // Numbers keep their source text; parsing them into double first loses
  // precision above 2^53, exactly where large asset byte counts start to matter.
  std::string text_;
  std::vector<JsonValue> items_;
  std::vector<std::pair<std::string, JsonValue>> members_;
};

// Throws TabularException(TabularErrorCode::ConfigInvalid, "json at offset N: ...").
JsonValue parseJson(std::string_view source, std::string_view what);

}  // namespace nitro::onnx::tabular::assets