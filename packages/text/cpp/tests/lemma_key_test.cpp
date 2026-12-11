// The lemmatizer lookup key (P2-gaps §9.4): NFC, then Unicode simple lowercase
// per code point. Expectations live in one fixture shared with the iOS and
// Android bindings, so three platforms cannot drift into three definitions of
// "the same word".

#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>
#include <vector>

#include "assets/json.hpp"
#include "base/lemma_key.hpp"
#include "base/sha256.hpp"
#include "utf8proc.h"

using nitro::onnx::text::LemmaKeyStatus;
using nitro::onnx::text::Sha256;
using nitro::onnx::text::kLemmaUnicodeVersion;
using nitro::onnx::text::kLowercaseMappingDigest;
using nitro::onnx::text::normalizeLemmaKey;
using nitro::onnx::text::assets::JsonValue;
using nitro::onnx::text::assets::parseJson;

#ifndef NITRO_ONNX_TEXT_FIXTURE_DIR
#error "NITRO_ONNX_TEXT_FIXTURE_DIR must point at tests/fixtures"
#endif

namespace {

int failures = 0;

void check(bool condition, const std::string& what) {
  if (!condition) {
    std::fprintf(stderr, "FAIL %s\n", what.c_str());
    ++failures;
  }
}

std::string readFile(const std::string& path) {
  std::FILE* file = std::fopen(path.c_str(), "rb");
  if (file == nullptr) {
    std::fprintf(stderr, "FAIL cannot open %s\n", path.c_str());
    ++failures;
    return {};
  }
  std::string out;
  char buffer[4096];
  while (const std::size_t read = std::fread(buffer, 1, sizeof(buffer), file)) out.append(buffer, read);
  std::fclose(file);
  return out;
}

std::vector<std::uint32_t> codePoints(const std::string& utf8) {
  std::vector<std::uint32_t> out;
  const auto* bytes = reinterpret_cast<const utf8proc_uint8_t*>(utf8.data());
  const auto total = static_cast<utf8proc_ssize_t>(utf8.size());
  utf8proc_ssize_t pos = 0;
  while (pos < total) {
    utf8proc_int32_t codePoint = 0;
    const utf8proc_ssize_t step = utf8proc_iterate(bytes + pos, total - pos, &codePoint);
    if (step < 0) break;
    out.push_back(static_cast<std::uint32_t>(codePoint));
    pos += step;
  }
  return out;
}

std::string hexList(const std::vector<std::uint32_t>& points) {
  std::string out;
  char buffer[16];
  for (const auto point : points) {
    std::snprintf(buffer, sizeof(buffer), "%sU+%04X", out.empty() ? "" : " ", static_cast<unsigned>(point));
    out += buffer;
  }
  return out;
}

// Recomputes the mapping-table digest the constant claims. Slow by design: it
// walks every scalar value, which is why the shipped code does not.
std::string computeMappingDigest() {
  Sha256 hasher;
  char codePointBytes[4];
  char mappedBytes[4];
  const auto put = [](char* buffer, std::uint32_t value) {
    buffer[0] = static_cast<char>((value >> 24) & 0xFF);
    buffer[1] = static_cast<char>((value >> 16) & 0xFF);
    buffer[2] = static_cast<char>((value >> 8) & 0xFF);
    buffer[3] = static_cast<char>(value & 0xFF);
  };
  for (std::uint32_t codePoint = 0; codePoint <= 0x10FFFF; ++codePoint) {
    if (codePoint >= 0xD800 && codePoint <= 0xDFFF) continue;
    put(codePointBytes, codePoint);
    put(mappedBytes, static_cast<std::uint32_t>(utf8proc_tolower(static_cast<utf8proc_int32_t>(codePoint))));
    hasher.update(std::string_view(codePointBytes, 4));
    hasher.update(std::string_view(mappedBytes, 4));
  }
  return hasher.hexDigest();
}

}  // namespace

int main() {
  const std::string source = readFile(std::string(NITRO_ONNX_TEXT_FIXTURE_DIR) + "/lemmatizer-lowercase-golden.json");
  if (source.empty()) return 1;

  const JsonValue document = parseJson(source, "lemmatizer-lowercase-golden.json");

  // A fixture written against a different table would keep passing while
  // describing a mapping this build no longer has.
  const JsonValue* version = document.find("unicodeVersion");
  check(version != nullptr && version->isString(), "fixture declares unicodeVersion");
  if (version != nullptr && version->isString()) {
    check(version->string() == kLemmaUnicodeVersion,
          "fixture unicodeVersion " + version->string() + " matches the table (" + std::string(kLemmaUnicodeVersion) + ")");
  }

  const JsonValue* cases = document.find("cases");
  check(cases != nullptr && cases->isArray() && !cases->items().empty(), "fixture has cases");

  bool sawComposed = false;
  bool sawCombining = false;

  if (cases != nullptr && cases->isArray()) {
    for (const JsonValue& entry : cases->items()) {
      const JsonValue* inputValue = entry.find("input");
      const JsonValue* expectedValue = entry.find("expected");
      check(inputValue != nullptr && inputValue->isString() && expectedValue != nullptr && expectedValue->isString(),
            "case declares input and expected");
      if (inputValue == nullptr || expectedValue == nullptr) continue;

      const std::string input = inputValue->string();
      const std::string expected = expectedValue->string();
      const std::string label = "case " + hexList(codePoints(input));

      std::string actual;
      const LemmaKeyStatus status = normalizeLemmaKey(input, actual);
      check(status == LemmaKeyStatus::Ok, label + ": normalizes");
      check(actual == expected, label + ": bytes " + actual + " vs " + expected);
      check(codePoints(actual) == codePoints(expected), label + ": code points " + hexList(codePoints(actual)));

      const JsonValue* declared = entry.find("expectedCodePoints");
      check(declared != nullptr && declared->isArray(), label + ": declares expectedCodePoints");
      if (declared != nullptr && declared->isArray()) {
        std::vector<std::uint32_t> listed;
        for (const JsonValue& point : declared->items()) listed.push_back(static_cast<std::uint32_t>(point.uint64()));
        // The declared points are compared with the bytes the function produced,
        // not with `expected`: a fixture that disagrees with itself must not pass.
        check(listed == codePoints(actual), label + ": expectedCodePoints " + hexList(listed));
      }

      const std::vector<std::uint32_t> inputPoints = codePoints(input);
      if (inputPoints.size() == 1 && inputPoints[0] == 0x00C9) sawComposed = true;
      if (inputPoints.size() == 2 && inputPoints[0] == 0x0045 && inputPoints[1] == 0x0301) sawCombining = true;
    }
  }

  // The pair is what forces the order: with `É` alone, an implementation that
  // skips NFC passes.
  check(sawComposed && sawCombining, "fixture keeps the É / E+U+0301 pair");

  std::string reused = "leftover";
  check(normalizeLemmaKey("", reused) == LemmaKeyStatus::Ok && reused.empty(), "empty input clears the output");

  std::string invalid;
  check(normalizeLemmaKey("\xFF", invalid) == LemmaKeyStatus::InvalidUtf8 && invalid.empty(),
        "invalid utf-8 is reported, not passed through");

  // Normalizing a key twice must not move it: the runtime stores keys, callers
  // compare them, and a non-idempotent key would make equality depend on how
  // many times a value travelled through the boundary.
  std::string once;
  std::string twice;
  check(normalizeLemmaKey("ẞÉİ", once) == LemmaKeyStatus::Ok, "mixed input normalizes");
  check(normalizeLemmaKey(once, twice) == LemmaKeyStatus::Ok && twice == once, "normalization is idempotent");

  // Same contract as kGraphemeRevision: the label must come from the table that
  // actually ran, not from a comment someone forgot to update.
  check(std::string(kLemmaUnicodeVersion) == utf8proc_unicode_version(),
        std::string("unicode version matches utf8proc (") + utf8proc_unicode_version() + ")");
  const std::string recomputed = computeMappingDigest();
  check(recomputed == kLowercaseMappingDigest, "mapping digest matches the linked table (" + recomputed + ")");

  if (failures == 0) {
    std::printf("lemma_key_test: ok\n");
    return 0;
  }
  std::fprintf(stderr, "lemma_key_test: %d failure(s)\n", failures);
  return 1;
}