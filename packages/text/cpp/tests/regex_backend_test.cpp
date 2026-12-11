// The tokenizer crate needs a regex engine (it will not compile without one of
// `onig` / `fancy-regex`), so the choice is part of our shipped behavior, not an
// internal detail. This test is the only place that exercises it: none of the
// other fixtures contain a `Regex` pattern, so a backend that silently stopped
// working would leave 29 green tests behind.
//
// Covers two things a compile-time check cannot:
//   - a `\p{...}` property class actually matches non-ASCII text;
//   - an unparsable pattern fails at load instead of at first encode.

#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "tokenizer/nitro_tokenizers_abi.h"

#ifndef NITRO_ONNX_TEXT_FIXTURE_DIR
#define NITRO_ONNX_TEXT_FIXTURE_DIR "tests/fixtures"
#endif

namespace {

int g_failures = 0;

void check(bool ok, const std::string& what) {
  std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}

std::string readFile(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

std::vector<std::string> decodeTokens(const NtEncodeResult& result) {
  std::vector<std::string> out;
  for (size_t i = 0; i < result.len; ++i) {
    const uint32_t start = result.token_offsets[i];
    const uint32_t end = result.token_offsets[i + 1];
    out.emplace_back(reinterpret_cast<const char*>(result.tokens_blob + start), end - start);
  }
  return out;
}

}  // namespace

int main() {
  const std::string json = readFile(std::string(NITRO_ONNX_TEXT_FIXTURE_DIR) + "/regex_split/tokenizer.json");
  check(!json.empty(), "fixture tokenizer.json is readable");

  NtTokenizerHandle handle =
      nt_tokenizer_create(reinterpret_cast<const uint8_t*>(json.data()), json.size());
  check(handle != nullptr, "regex_split tokenizer loads");
  if (handle == nullptr) return 1;

  // "Hello, world! 南京市" — `\s+` drops the space, `\p{P}` drops ',' and '!'.
  // `\p{P}` is the part std::regex cannot express at all, and the CJK token is
  // the part a byte-oriented engine would chop.
  const std::string text = "Hello, world! 南京市";
  NtEncodeResult result{};
  const bool encoded =
      nt_tokenizer_encode(handle, text.data(), text.size(), 0, &result) == 0;
  check(encoded, "encode succeeds");
  if (!encoded) {
    nt_tokenizer_free(handle);
    return 1;
  }

  check(result.len == 3, "three pieces survive the split");
  if (result.len == 3) {
    check(result.ids[0] == 1 && result.ids[1] == 2 && result.ids[2] == 3, "ids are Hello/world/南京市");
    const std::vector<std::string> tokens = decodeTokens(result);
    check(tokens.size() == 3 && tokens[0] == "Hello" && tokens[1] == "world" && tokens[2] == "南京市",
          "pieces exclude whitespace and punctuation");
    // UTF-8 byte offsets: the CJK piece starts after "Hello, world! " (14 bytes).
    check(result.offsets[0] == 0 && result.offsets[1] == 5, "first span is (0,5)");
    check(result.offsets[2] == 7 && result.offsets[3] == 12, "second span is (7,12), i.e. the comma was removed");
    check(result.offsets[4] == 14 && result.offsets[5] == 23, "third span is (14,23) in bytes, not code points");
  }
  nt_encode_result_free(&result);
  nt_tokenizer_free(handle);

  // A pattern the engine cannot parse must fail at load. Handing back a tokenizer
  // that throws on the first encode would push the discovery into a user request.
  const std::string badPattern = R"({"version":"1.0","truncation":null,"padding":null,)"
                                 R"("added_tokens":[],"normalizer":null,)"
                                 R"("pre_tokenizer":{"type":"Split",)"
                                 R"("pattern":{"Regex":"\\p{NotAProperty}"},)"
                                 R"("behavior":"Removed","invert":false},)"
                                 R"("post_processor":null,"decoder":null,)"
                                 R"("model":{"type":"WordLevel","vocab":{"[UNK]":0},)"
                                 R"("unk_token":"[UNK]"}})";
  NtTokenizerHandle rejected =
      nt_tokenizer_create(reinterpret_cast<const uint8_t*>(badPattern.data()), badPattern.size());
  check(rejected == nullptr, "unparsable regex is rejected at load");

  if (g_failures == 0) std::printf("REGEX BACKEND OK\n");
  return g_failures == 0 ? 0 : 1;
}