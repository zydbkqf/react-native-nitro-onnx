#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

#include "jieba/jieba_adapter.hpp"

using namespace nitro::onnx::text;

static std::string gDictDir = NITRO_ONNX_TEXT_JIEBA_DICT_DIR;

static int gFailures = 0;

#define CHECK(cond)                                                       \
  do {                                                                    \
    if (!(cond)) {                                                        \
      printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);              \
      gFailures++;                                                        \
    }                                                                     \
  } while (0)

// Minimal UTF-8 walker: tells whether a code point takes two UTF-16 units and
// slices a string by UTF-16 code unit offsets without needing tables.
static size_t utf16Units(std::string_view text) {
  size_t units = 0;
  for (size_t i = 0; i < text.size();) {
    unsigned char lead = static_cast<unsigned char>(text[i]);
    size_t len = 1;
    if (lead >= 0xF0) {
      len = 4;
    } else if (lead >= 0xE0) {
      len = 3;
    } else if (lead >= 0xC0) {
      len = 2;
    }
    units += (len == 4) ? 2 : 1;
    i += len;
  }
  return units;
}

static std::string sliceUtf16(std::string_view text, int32_t start, int32_t end) {
  size_t units = 0;
  size_t beginByte = text.size();
  size_t endByte = text.size();
  for (size_t i = 0; i < text.size();) {
    if (units == static_cast<size_t>(start)) beginByte = i;
    if (units == static_cast<size_t>(end)) endByte = i;
    unsigned char lead = static_cast<unsigned char>(text[i]);
    size_t len = lead >= 0xF0 ? 4 : lead >= 0xE0 ? 3 : lead >= 0xC0 ? 2 : 1;
    units += (len == 4) ? 2 : 1;
    i += len;
  }
  if (units == static_cast<size_t>(start)) beginByte = text.size();
  if (units == static_cast<size_t>(end)) endByte = text.size();
  if (beginByte == text.size() || endByte == text.size()) {
    return std::string(text.substr(beginByte));
  }
  return std::string(text.substr(beginByte, endByte - beginByte));
}

// Every token must be exactly the input slice its span points at, and the
// tokens must tile the input in order (cppjieba emits its separators as words).
static void expectTiling(std::string_view text, const JiebaResult& res) {
  CHECK(res.status == JiebaStatus::Ok);
  int32_t cursor = 0;
  for (const auto& token : res.tokens) {
    CHECK(token.span.start == cursor);
    CHECK(token.span.end >= token.span.start);
    CHECK(token.text == sliceUtf16(text, token.span.start, token.span.end));
    CHECK(!token.tag.empty());
    cursor = token.span.end;
  }
  CHECK(static_cast<size_t>(cursor) == utf16Units(text));
}

static void expectTokens(const JiebaResult& res,
                         const std::vector<std::string>& words,
                         const std::vector<std::string>& tags) {
  CHECK(res.tokens.size() == words.size());
  if (res.tokens.size() != words.size()) return;
  for (size_t i = 0; i < words.size(); ++i) {
    CHECK(res.tokens[i].text == words[i]);
    CHECK(res.tokens[i].tag == tags[i]);
  }
}

int main() {
  JiebaSegmenter seg;

  // An unreadable dictionary must be reported, not fatal: cppjieba itself
  // XCHECKs the path and would exit() the app.
  JiebaResult bad = seg.load(gDictDir + "/nope.utf8", gDictDir + "/hmm_model.utf8");
  CHECK(bad.status == JiebaStatus::DictLoadFailed);
  CHECK(!seg.loaded());

  JiebaResult missingHmm =
      seg.load(gDictDir + "/jieba.dict.utf8", gDictDir + "/nope.utf8");
  CHECK(missingHmm.status == JiebaStatus::HmmLoadFailed);

  // Malformed-but-readable files must be rejected by the adapter's pre-flight
  // check instead of reaching cppjieba's fatal XCHECK (which aborts the host).
  const std::filesystem::path malformedRoot =
      std::filesystem::path(NITRO_ONNX_TEXT_TEST_TMP) / "jieba_malformed";
  std::filesystem::remove_all(malformedRoot);
  std::filesystem::create_directories(malformedRoot);
  auto writeFile = [&](const std::string& name, const std::string& bytes) {
    std::ofstream out(malformedRoot / name, std::ios::binary | std::ios::trunc);
    out << bytes;
  };

  writeFile("bad-cols.dict", "AT&T 3\n");
  JiebaResult badDict = seg.load((malformedRoot / "bad-cols.dict").string(), gDictDir + "/hmm_model.utf8");
  CHECK(badDict.status == JiebaStatus::DictLoadFailed);
  CHECK(!seg.loaded());

  writeFile("empty.dict", "");
  JiebaResult emptyDict = seg.load((malformedRoot / "empty.dict").string(), gDictDir + "/hmm_model.utf8");
  CHECK(emptyDict.status == JiebaStatus::DictLoadFailed);

  writeFile("bad.hmm", "a b c\n");
  JiebaResult badHmm = seg.load(gDictDir + "/jieba.dict.utf8", (malformedRoot / "bad.hmm").string());
  CHECK(badHmm.status == JiebaStatus::HmmLoadFailed);

  writeFile("bad-user.dict", "词 9 n extra\n");
  JiebaResult badUser = seg.load(gDictDir + "/jieba.dict.utf8", gDictDir + "/hmm_model.utf8",
                                 (malformedRoot / "bad-user.dict").string());
  CHECK(badUser.status == JiebaStatus::UserDictLoadFailed);

  JiebaResult load = seg.load(gDictDir + "/jieba.dict.utf8", gDictDir + "/hmm_model.utf8");
  CHECK(load.status == JiebaStatus::Ok);
  CHECK(seg.loaded());

  // Dictionary + HMM split, ictclas tags.
  std::string_view tiananmen = "我爱北京天安门";
  JiebaResult r = seg.segment(tiananmen, true);
  expectTiling(tiananmen, r);
  expectTokens(r, {"我", "爱", "北京", "天安门"}, {"r", "v", "ns", "ns"});

  // Mixed script: fullwidth punctuation and an astral code point. The emoji
  // occupies two UTF-16 units, so 中文 ends at 14 and the emoji spans 14..16.
  std::string_view mixed = "Hello world！中文😀测试";
  r = seg.segment(mixed, true);
  expectTiling(mixed, r);
  CHECK(r.tokens.size() == 7);
  if (r.tokens.size() == 7) {
    CHECK(r.tokens[0].text == "Hello" && r.tokens[0].tag == "eng");
    CHECK(r.tokens[1].text == " " && r.tokens[1].span.start == 5);
    CHECK(r.tokens[3].text == "！" && r.tokens[3].span.start == 11);
    CHECK(r.tokens[4].text == "中文" && r.tokens[4].span.start == 12 &&
          r.tokens[4].span.end == 14);
    CHECK(r.tokens[5].text == "😀" && r.tokens[5].span.start == 14 &&
          r.tokens[5].span.end == 16);
    CHECK(r.tokens[6].text == "测试" && r.tokens[6].span.end == 18);
  }

  // Long sentence with dictionary words, a fullwidth comma and an OOV name.
  std::string_view classic = "小明硕士毕业于中国科学院计算所，后在日本京都大学深造";
  r = seg.segment(classic, true);
  expectTiling(classic, r);
  expectTokens(r,
               {"小明", "硕士", "毕业", "于", "中国科学院", "计算所", "，", "后", "在",
                "日本京都大学", "深造"},
               {"x", "n", "n", "p", "nt", "n", "x", "f", "p", "nt", "v"});

  // hmm=true discovers the OOV word 杭研; without HMM the max-probability
  // path still emits the unknown run as one buffer word, so the flag is not
  // allowed to change the tiling contract, only the dictionary-free merge.
  std::string_view oov = "他来到了网易杭研大厦";
  r = seg.segment(oov, true);
  expectTiling(oov, r);
  bool sawHangYan = false;
  for (const auto& token : r.tokens) sawHangYan = sawHangYan || token.text == "杭研";
  CHECK(sawHangYan);

  r = seg.segment(oov, false);
  expectTiling(oov, r);

  // Empty and whitespace-only inputs are legal: no tokens, no error.
  r = seg.segment("", true);
  CHECK(r.status == JiebaStatus::Ok && r.tokens.empty());
  std::string_view spaces = " \t";
  r = seg.segment(spaces, true);
  expectTiling(spaces, r);
  CHECK(r.tokens.size() == 2);

  // Malformed UTF-8 is reported before offsets are computed.
  std::string broken = "中文";
  broken.push_back(static_cast<char>(0xFF));
  r = seg.segment(broken, true);
  CHECK(r.status == JiebaStatus::InvalidUtf8Input);
  CHECK(r.tokens.empty());

  printf(gFailures == 0 ? "jieba_adapter_test: all checks passed\n"
                        : "jieba_adapter_test: %d failure(s)\n",
         gFailures);
  return gFailures == 0 ? 0 : 1;
}
