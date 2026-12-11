// The manifest parser is the runtime's only JSON reader, so these tests cover
// the rules where a permissive parser would be dangerous rather than merely
// convenient: duplicate keys, lone surrogates, raw control characters, trailing
// content, and numbers that do not fit their declared type.

#include <cstdio>
#include <string>
#include <string_view>

#include "TextErrors.hpp"
#include "assets/json.hpp"

using nitro::onnx::text::TextErrorCode;
using nitro::onnx::text::TextException;
using nitro::onnx::text::assets::JsonValue;
using nitro::onnx::text::assets::parseJson;

namespace {

int failures = 0;

void check(bool condition, const std::string& what) {
  if (!condition) {
    std::fprintf(stderr, "FAIL %s\n", what.c_str());
    ++failures;
  }
}

template <typename Function>
void checkRejected(Function&& function, const std::string& fragment, const std::string& what) {
  try {
    function();
  } catch (const TextException& error) {
    if (error.code() != TextErrorCode::ConfigInvalid) {
      std::fprintf(stderr, "FAIL %s: wrong code %s\n", what.c_str(), error.what());
      ++failures;
      return;
    }
    const std::string message(error.what());
    if (message.find(fragment) == std::string::npos) {
      std::fprintf(stderr, "FAIL %s: message \"%s\" lacks \"%s\"\n", what.c_str(), error.what(), fragment.c_str());
      ++failures;
    }
    return;
  }
  std::fprintf(stderr, "FAIL %s: accepted\n", what.c_str());
  ++failures;
}

JsonValue parse(std::string_view text) { return parseJson(text, "test.json"); }

}  // namespace

int main() {
  {
    const JsonValue document = parse(R"({"a": 1, "b": [true, false, null], "c": "x"})");
    check(document.isObject(), "object type");
    check(document.find("a") != nullptr && document.find("a")->uint64() == 1, "integer member");
    check(document.find("b")->items().size() == 3, "array size");
    check(document.find("b")->items()[0].boolean(), "boolean member");
    check(document.find("c")->string() == "x", "string member");
    check(document.find("missing") == nullptr, "absent key is null, not an error");
  }
  {
    // Escapes, including a surrogate pair, decode to UTF-8.
    const JsonValue document = parse(R"({"s": "a\u00e9\u20ac\ud83d\ude00"})");
    check(document.find("s")->string() == "aé€😀", "escapes decode");
  }
  {
    // Large integers keep their exact value: a double would round 2^53+1 here.
    const JsonValue document = parse(R"({"n": 9007199254740993})");
    check(document.find("n")->uint64() == 9007199254740993ULL, "64-bit integers stay exact");
  }

  checkRejected([] { parse(R"({"a": 1, "a": 2})"); }, "duplicate key", "duplicate key");
  checkRejected([] { parse(R"({"s": "\ud800"})"); }, "surrogate", "lone high surrogate");
  checkRejected([] { parse(R"({"s": "\udc00"})"); }, "surrogate", "lone low surrogate");
  checkRejected([] { parse("{\"s\": \"a\nb\"}"); }, "control character", "raw newline in a string");
  check(parse(R"({"a": 1 } )").find("a")->uint64() == 1, "surrounding whitespace is fine");
  checkRejected([] { parse(R"({"a": 1}{"b": 2})"); }, "trailing content", "trailing document");
  checkRejected([] { parse(R"({"a": 1.5})").find("a")->uint64(); }, "not an unsigned 64-bit integer", "fractional bytes");
  checkRejected([] { parse(R"({"a": 1e3})").find("a")->uint64(); }, "not an unsigned 64-bit integer", "exponent form");
  checkRejected([] { parse(R"({"a": -1})").find("a")->uint64(); }, "not an unsigned 64-bit integer", "negative count");
  checkRejected([] { parse(R"({"a": 18446744073709551616})").find("a")->uint64(); }, "overflow", "value past 2^64-1");
  checkRejected([] { parse(R"({"a": 1,})"); }, "trailing comma in an object", "trailing comma in an object");
  checkRejected([] { parse(R"([1,])"); }, "trailing comma in an array", "trailing comma in an array");
  checkRejected([] { parse(R"({"a": })"); }, "number has no integer part", "missing value");
  checkRejected([] { parse(R"({"a": 1)"); }, "expected ',' or '}'", "unterminated object");
  checkRejected([] { parse(R"("unterminated)"); }, "unterminated string", "unterminated string");
  checkRejected([] { parse(R"({"a": "\x"})"); }, "unknown escape", "unknown escape");
  checkRejected([] { parse("[\"\\ud800\\u0041\"]"); }, "non-surrogate", "high surrogate then a plain escape");
  checkRejected(
      [] {
        // 65 nested arrays: past the depth limit, so a hostile manifest cannot
        // turn into a stack overflow in the app.
        // 70 levels of a non-empty nesting: an empty innermost array would stop
        // the descent before the limit is reached.
        std::string payload(70, '[');
        payload += '1';
        payload.append(70, ']');
        parse(payload);
      },
      "nesting deeper than 64 levels", "depth limit");

  if (failures != 0) {
    std::fprintf(stderr, "assets_json_test: %d failure(s)\n", failures);
    return 1;
  }
  std::printf("assets_json_test: ok\n");
  return 0;
}