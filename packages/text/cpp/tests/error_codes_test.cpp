// The wire error contract (P2-gaps §5.4): one list in TextErrors.def, a table
// generated from it, and a message format the JS side parses back. The JS half
// of this test lives in tests/error_codes_test.mjs and compares the same list
// against src/internal/errors.ts.

#include <cstdio>
#include <cstring>
#include <set>
#include <string>

#include "TextErrors.hpp"

using namespace nitro::onnx::text;

namespace {

int g_failures = 0;

void check(bool ok, const std::string& what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++g_failures;
  }
}

bool isWireName(const char* name) {
  if (name == nullptr || name[0] < 'A' || name[0] > 'Z') return false;
  for (const char* cursor = name; *cursor != '\0'; cursor++) {
    const bool ok = (*cursor >= 'A' && *cursor <= 'Z') || (*cursor >= '0' && *cursor <= '9') ||
                    *cursor == '_';
    if (!ok) return false;
  }
  return true;
}

// Enum and table are generated from the same file, so a mismatch means someone
// edited one of the two by hand instead of the .def.
void testTableMatchesEnum() {
  check(kTextErrorCodeCount == static_cast<size_t>(TextErrorCode::MemoryLimitExceeded) + 1,
        "table covers every enumerator");
  std::set<std::string> seen;
  for (size_t i = 0; i < kTextErrorCodeCount; i++) {
    const char* name = kTextErrorCodeNames[i];
    check(isWireName(name), std::string("wire name is uppercase: ") + (name ? name : "(null)"));
    check(seen.insert(name).second, std::string("wire name is unique: ") + name);
    check(std::strcmp(textErrorCodeName(static_cast<TextErrorCode>(i)), name) == 0,
          std::string("name lookup follows declaration order: ") + name);
  }
  check(std::strcmp(textErrorCodeName(static_cast<TextErrorCode>(kTextErrorCodeCount)), "INTERNAL") == 0,
        "out-of-range value is INTERNAL");
}

// The JS parser splits on the first colon; the prefix must therefore be exactly
// one code, and everything after the first colon must survive untouched.
void testExceptionMessage() {
  const TextException plain(TextErrorCode::NotLoaded, "detect() needs a loaded model");
  check(std::string(plain.what()) == "NOT_LOADED: detect() needs a loaded model", "message carries the code");

  const TextException colon(TextErrorCode::InputTooLong, "sample 3: 512 > 128");
  check(std::string(colon.what()) == "INPUT_TOO_LONG: sample 3: 512 > 128",
        "detail keeps its own colons");

  const TextException empty(TextErrorCode::AssetNotFound, "");
  check(std::string(empty.what()) == "ASSET_NOT_FOUND: ", "empty detail keeps the prefix");

  check(colon.code() == TextErrorCode::InputTooLong, "code survives the round trip");
}

// P2 codes must exist as enumerators: a missing one would make the C++ side
// unable to raise what the JS side documents.
void testP2Codes() {
  check(std::strcmp(textErrorCodeName(TextErrorCode::AssetNotFound), "ASSET_NOT_FOUND") == 0, "asset not found");
  check(std::strcmp(textErrorCodeName(TextErrorCode::AssetIntegrityMismatch), "ASSET_INTEGRITY_MISMATCH") == 0,
        "asset integrity");
  check(std::strcmp(textErrorCodeName(TextErrorCode::AssetExtractFailed), "ASSET_EXTRACT_FAILED") == 0,
        "asset extract");
  check(std::strcmp(textErrorCodeName(TextErrorCode::ComponentUnavailable), "COMPONENT_UNAVAILABLE") == 0,
        "component unavailable");
  check(std::strcmp(textErrorCodeName(TextErrorCode::LanguageUnavailable), "LANGUAGE_UNAVAILABLE") == 0,
        "language unavailable");
  check(std::strcmp(textErrorCodeName(TextErrorCode::ModelSemanticMismatch), "MODEL_SEMANTIC_MISMATCH") == 0,
        "model semantic mismatch");
  check(std::strcmp(textErrorCodeName(TextErrorCode::TokenizerLayoutUnsupported), "TOKENIZER_LAYOUT_UNSUPPORTED") == 0,
        "tokenizer layout");
  check(std::strcmp(textErrorCodeName(TextErrorCode::LemmaNotFound), "LEMMA_NOT_FOUND") == 0, "lemma not found");
  check(std::strcmp(textErrorCodeName(TextErrorCode::RequestCancelled), "REQUEST_CANCELLED") == 0,
        "request cancelled");
  check(std::strcmp(textErrorCodeName(TextErrorCode::MemoryLimitExceeded), "MEMORY_LIMIT_EXCEEDED") == 0,
        "memory limit");
}

}  // namespace

int main() {
  testTableMatchesEnum();
  testExceptionMessage();
  testP2Codes();

  if (g_failures == 0) {
    std::printf("error_codes_test: all checks passed\n");
    return 0;
  }
  std::fprintf(stderr, "error_codes_test: %d failure(s)\n", g_failures);
  return 1;
}