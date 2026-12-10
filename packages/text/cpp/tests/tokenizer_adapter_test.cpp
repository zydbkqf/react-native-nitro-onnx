// Parity check: C++ adapter over the Rust tokenizer must reproduce the Python
// golden (ids, UTF-16 offsets, word ids) for the fixture tokenizer.
//
// Run: /tmp/text-build/tokenizer_adapter_test

#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "tokenizer/nitro_tokenizers_abi.h"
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

// §8.2: pair fixtures × 3 must agree on sequence ids, type ids, word ids,
// special mask and per-side offsets (§4.1). `expectTypeOneOnB` separates BERT's
// `type_ids = 0/1` template from RoBERTa / DeBERTa's all-zero one.
void checkPairFixture(const std::string& name, bool expectTypeOneOnB) {
  const std::string dir = NITRO_ONNX_TEXT_FIXTURE_DIR "/pair/" + name;
  auto adapter = TokenizerAdapter::fromJson(readFile(dir + "/tokenizer.json"));
  if (!adapter) {
    std::printf("  FAIL [%s] cannot load tokenizer.json\n", name.c_str());
    ++g_failures;
    return;
  }
  if (TokenizerAdapter::abiVersion() != NITRO_TOKENIZER_ABI_EXPECTED) {
    std::printf("  FAIL [%s] abi version %u\n", name.c_str(), TokenizerAdapter::abiVersion());
    ++g_failures;
  }

  const std::string a = "Dr. Smith arrived.";
  const std::string b = "john@example.com is the contact.";
  TokenizedPair pair;
  const auto err = adapter->encodePair(a, b, true, pair);
  if (err != TokenizerError::None) {
    std::printf("  FAIL [%s] encodePair error %s\n", name.c_str(), toString(err));
    ++g_failures;
    return;
  }

  const size_t n = pair.ids.size();
  const int64_t aLen = utf16Length(a);
  const int64_t bLen = utf16Length(b);
  if (pair.sequenceIds.front() != -1 || pair.sequenceIds.back() != -1) {
    std::printf("  FAIL [%s] template must open and close with a special\n", name.c_str());
    ++g_failures;
  }

  // Walk the layout once: A run, separator, B run, and special-only edges.
  bool sawA = false;
  bool sawB = false;
  bool sepBetween = false;
  bool leftA = false;
  for (size_t i = 0; i < n; ++i) {
    switch (pair.sequenceIds[i]) {
      case 0:
        if (sawB) {
          std::printf("  FAIL [%s] A token after B at %zu\n", name.c_str(), i);
          ++g_failures;
        }
        sawA = true;
        leftA = false;
        break;
      case 1:
        if (!sawB) sepBetween = sawA && leftA;
        sawB = true;
        break;
      default:
        if (sawA && !sawB) leftA = true;
        break;
    }
  }
  if (!sawA || !sawB) {
    std::printf("  FAIL [%s] both sides must own tokens\n", name.c_str());
    ++g_failures;
  }
  if (!sepBetween) {
    std::printf("  FAIL [%s] missing separator special between A and B\n", name.c_str());
    ++g_failures;
  }

  int32_t firstA = -1;
  int32_t firstB = -1;
  for (size_t i = 0; i < n; ++i) {
    if (pair.sequenceIds[i] == 0) {
      if (firstA < 0) firstA = pair.wordIds[i];
      if (pair.offsets[i].start < 0 || pair.offsets[i].end > aLen ||
          pair.offsets[i].end < pair.offsets[i].start) {
        std::printf("  FAIL [%s] A offset out of range at %zu\n", name.c_str(), i);
        ++g_failures;
      }
    } else if (pair.sequenceIds[i] == 1) {
      if (firstB < 0) firstB = pair.wordIds[i];
      if (pair.offsets[i].start < 0 || pair.offsets[i].end > bLen ||
          pair.offsets[i].end < pair.offsets[i].start) {
        std::printf("  FAIL [%s] B offset out of range at %zu\n", name.c_str(), i);
        ++g_failures;
      }
      if (expectTypeOneOnB && pair.typeIds[i] != 1) {
        std::printf("  FAIL [%s] B token #%zu type id %d\n", name.c_str(), i, pair.typeIds[i]);
        ++g_failures;
        break;
      }
      if (!expectTypeOneOnB && pair.typeIds[i] != 0) {
        std::printf("  FAIL [%s] all-zero template got type %d at %zu\n", name.c_str(),
                    pair.typeIds[i], i);
        ++g_failures;
        break;
      }
    } else if (pair.offsets[i].start != -1 || pair.offsets[i].end != -1) {
      std::printf("  FAIL [%s] special #%zu must keep the sentinel\n", name.c_str(), i);
      ++g_failures;
    }
  }
  if (firstA != 0 || firstB != 0) {
    std::printf("  FAIL [%s] word ids must restart at 0 per side (got %d / %d)\n", name.c_str(),
                firstA, firstB);
    ++g_failures;
  } else {
    std::printf("  pair [%s] word_ids mode: independent\n", name.c_str());
  }

  // §4.2 empty-side rules: the live side still restarts at 0 and both-empty
  // leaves every token as a -1 special.
  TokenizedPair onlyB;
  if (adapter->encodePair("", b, true, onlyB) != TokenizerError::None) {
    std::printf("  FAIL [%s] empty A rejected\n", name.c_str());
    ++g_failures;
  } else {
    int32_t first = -1;
    for (size_t i = 0; i < onlyB.ids.size(); ++i) {
      if (onlyB.sequenceIds[i] == 1) {
        first = onlyB.wordIds[i];
        break;
      }
    }
    if (first != 0) {
      std::printf("  FAIL [%s] empty A: B first word id %d\n", name.c_str(), first);
      ++g_failures;
    }
  }
  TokenizedPair bothEmpty;
  if (adapter->encodePair("", "", true, bothEmpty) != TokenizerError::None) {
    std::printf("  FAIL [%s] both-empty rejected\n", name.c_str());
    ++g_failures;
  } else {
    for (size_t i = 0; i < bothEmpty.wordIds.size(); ++i) {
      if (bothEmpty.wordIds[i] != -1) {
        std::printf("  FAIL [%s] both-empty word id %d at %zu\n", name.c_str(),
                    bothEmpty.wordIds[i], i);
        ++g_failures;
        break;
      }
    }
  }

  // §3.2 only_second: the query half survives, the document half is the only
  // side that can be cut, and the closing special is still the last token.
  TokenizedSequence aOnly;
  if (adapter->encode(a, false, aOnly) != TokenizerError::None) {
    std::printf("  FAIL [%s] cannot count A tokens\n", name.c_str());
    ++g_failures;
    return;
  }
  const size_t budget = aOnly.ids.size() + 8;
  if (adapter->setTruncation(budget, PairTruncationStrategy::OnlySecond) != TokenizerError::None) {
    std::printf("  FAIL [%s] setTruncation(_v2)\n", name.c_str());
    ++g_failures;
  } else {
    TokenizedPair cut;
    const auto cerr = adapter->encodePair(a, b + " " + b + " " + b, true, cut);
    if (cerr != TokenizerError::None) {
      std::printf("  FAIL [%s] truncated encodePair error %s\n", name.c_str(), toString(cerr));
      ++g_failures;
    } else {
      if (cut.ids.size() > budget) {
        std::printf("  FAIL [%s] budget ignored: %zu tokens\n", name.c_str(), cut.ids.size());
        ++g_failures;
      }
      bool keptA = false;
      for (auto s : cut.sequenceIds) keptA = keptA || s == 0;
      if (!keptA) {
        std::printf("  FAIL [%s] only_second dropped the A side\n", name.c_str());
        ++g_failures;
      }
      if (cut.sequenceIds.back() != -1) {
        std::printf("  FAIL [%s] truncation cut the closing special\n", name.c_str());
        ++g_failures;
      }
    }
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

  // Pair surface (§3.2, §3.6, §4): three templates, BERT tags B with type 1.
  checkPairFixture("bert", true);
  checkPairFixture("roberta", false);
  checkPairFixture("deberta", false);

  if (g_failures == 0) {
    std::printf("tokenizer_adapter: all checks passed (%zu cases)\n", cases);
    return 0;
  }
  std::printf("tokenizer_adapter: %d failure(s)\n", g_failures);
  return 1;
}
