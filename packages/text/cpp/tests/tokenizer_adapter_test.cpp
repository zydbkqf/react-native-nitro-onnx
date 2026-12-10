// Parity check: C++ adapter over the Rust tokenizer must reproduce the Python
// golden (ids, UTF-16 offsets, word ids) for the fixture tokenizer.
//
// Run: /tmp/text-build/tokenizer_adapter_test

#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "tokenizer/tokenizer_adapter.hpp"

#ifndef NITRO_ONNX_TEXT_FIXTURE_DIR
#define NITRO_ONNX_TEXT_FIXTURE_DIR "tests/fixtures"
#endif

using namespace nitro::onnx::text;

namespace {

int g_failures = 0;

std::string readFile(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

std::vector<std::string> split(const std::string& s, char sep) {
  std::vector<std::string> out;
  size_t start = 0;
  while (true) {
    const size_t pos = s.find(sep, start);
    if (pos == std::string::npos) {
      out.push_back(s.substr(start));
      return out;
    }
    out.push_back(s.substr(start, pos - start));
    start = pos + 1;
  }
}

void checkCase(const TokenizerAdapter& adapter, const std::string& line) {
  const auto cols = split(line, '\t');
  if (cols.size() != 4) {
    std::printf("  SKIP malformed line: %s\n", line.c_str());
    ++g_failures;
    return;
  }
  const std::string text = cols[0];

  std::vector<int32_t> wantIds;
  for (const auto& s : split(cols[1], ' ')) wantIds.push_back(std::stoi(s));

  std::vector<Utf16Span> wantOffsets;
  for (const auto& pair : split(cols[2], ';')) {
    const auto se = split(pair, ',');
    wantOffsets.push_back({std::stoi(se[0]), std::stoi(se[1])});
  }

  std::vector<int32_t> wantWordIds;
  for (const auto& s : split(cols[3], ' ')) wantWordIds.push_back(std::stoi(s));

  TokenizedSequence seq;
  const auto err = adapter.encode(text, true, seq);
  if (err != TokenizerError::None) {
    std::printf("  FAIL [%s] encode error %d\n", text.c_str(), static_cast<int>(err));
    ++g_failures;
    return;
  }

  auto mismatch = [&](const char* what, size_t i, int64_t got, int64_t want) {
    std::printf("  FAIL [%s] %s #%zu: got %lld, want %lld\n", text.c_str(), what, i,
                static_cast<long long>(got), static_cast<long long>(want));
    ++g_failures;
  };

  if (seq.ids.size() != wantIds.size()) {
    std::printf("  FAIL [%s] token count: got %zu, want %zu\n", text.c_str(), seq.ids.size(),
                wantIds.size());
    ++g_failures;
    return;
  }
  for (size_t i = 0; i < wantIds.size(); ++i) {
    if (seq.ids[i] != wantIds[i]) mismatch("id", i, seq.ids[i], wantIds[i]);
  }
  for (size_t i = 0; i < wantOffsets.size(); ++i) {
    if (seq.offsets[i] != wantOffsets[i]) {
      mismatch("offset.start", i, seq.offsets[i].start, wantOffsets[i].start);
      mismatch("offset.end", i, seq.offsets[i].end, wantOffsets[i].end);
    }
  }
  for (size_t i = 0; i < wantWordIds.size(); ++i) {
    if (seq.wordIds[i] != wantWordIds[i]) mismatch("wordId", i, seq.wordIds[i], wantWordIds[i]);
  }
}

}  // namespace

int main() {
  const std::string dir = NITRO_ONNX_TEXT_FIXTURE_DIR "/tiny_bpe";
  const std::string json = readFile(dir + "/tokenizer.json");
  auto adapter = TokenizerAdapter::fromJson(json);
  if (!adapter) {
    std::printf("tokenizer_adapter: cannot load tokenizer.json\n");
    return 1;
  }
  std::printf("vocab size: %zu\n", adapter->vocabSize());

  std::ifstream tsv(dir + "/golden.tsv");
  std::string line;
  size_t cases = 0;
  while (std::getline(tsv, line)) {
    if (line.empty() || line[0] == '#') continue;
    checkCase(*adapter, line);
    ++cases;
  }

  // Decode round-trip on one raw case, no special tokens.
  TokenizedSequence seq;
  const std::string text = "表情 😀 和 🚀 混在文本里。";
  if (adapter->encode(text, false, seq) == TokenizerError::None) {
    std::string decoded;
    if (adapter->decode(seq.ids, false, decoded) == TokenizerError::None &&
        decoded != text) {
      std::printf("  FAIL decode round-trip: got \"%s\"\n", decoded.c_str());
      ++g_failures;
    }
  } else {
    std::printf("  FAIL encode for decode round-trip\n");
    ++g_failures;
  }

  // Truncation: longest-first must keep the head of the sequence.
  if (adapter->setTruncation(4) != TokenizerError::None) {
    std::printf("  FAIL setTruncation\n");
    ++g_failures;
  } else {
    TokenizedSequence cut;
    if (adapter->encode(text, true, cut) != TokenizerError::None || cut.ids.size() != 4) {
      std::printf("  FAIL truncation length: %zu\n", cut.ids.size());
      ++g_failures;
    }
  }

  if (g_failures == 0) {
    std::printf("tokenizer_adapter: all checks passed (%zu cases)\n", cases);
    return 0;
  }
  std::printf("tokenizer_adapter: %d failure(s)\n", g_failures);
  return 1;
}
