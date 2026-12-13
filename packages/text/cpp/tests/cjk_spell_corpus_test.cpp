// spell/zh 的准确率度量：三份正确语料（人名地名、技术、叙事）+ 三组四字错形清单。
//
// 正确语料只度量误报：`check()` 在小语料上给出多少条建议，折算成每千字多少条。
// 错形清单分三组：
//   recoverable - 左边不在词典、右边在、只差一个同音字，替换规则应当全部命中（召回）；
//   curated     - 左边本身就在词典里，靠混淆集的行才抓得到，测的是"行还在不在"；
//   undecidable - 左右都是词典里的词、混淆集里也没行，按设计必须沉默，把限制写死。
//
// 语料是手工维护的小样本，不是标注数据集：它的价值在于"改动前后同一条曲线"，
// 不在于绝对数字。真正的规模评估要接真实业务文本，见 README 的说明。

#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "spell/CjkSpellEngine.hpp"

#ifndef NITRO_ONNX_TEXT_ZH_DICT_DIR
#define NITRO_ONNX_TEXT_ZH_DICT_DIR ""
#endif
#ifndef NITRO_ONNX_TEXT_JIEBA_DICT_DIR
#define NITRO_ONNX_TEXT_JIEBA_DICT_DIR ""
#endif
#ifndef NITRO_ONNX_TEXT_SPELL_CORPUS_DIR
#define NITRO_ONNX_TEXT_SPELL_CORPUS_DIR ""
#endif

using namespace nitro::onnx::text;

namespace {

int g_failures = 0;

void check(bool ok, const std::string& what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL %s\n", what.c_str());
    ++g_failures;
  }
}

std::string readFile(const std::string& path) {
  std::ifstream file(path);
  if (!file) return std::string();
  std::ostringstream buffer;
  buffer << file.rdbuf();
  return buffer.str();
}

size_t codePoints(const std::string& text) {
  size_t count = 0;
  for (unsigned char byte : text) {
    if ((byte & 0xC0) != 0x80) ++count;
  }
  return count;
}

std::vector<std::string> contentLines(const std::string& text) {
  std::vector<std::string> lines;
  std::istringstream stream(text);
  std::string line;
  while (std::getline(stream, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty() || line.front() == '#') continue;
    lines.push_back(line);
  }
  return lines;
}

struct Tables {
  SpellLexicon lexicon;
  SpellConfusion confusion;
  SpellPinyin pinyin;
  bool ok = false;
};

Tables loadTables() {
  Tables tables;
  tables.ok =
      tables.lexicon.load(readFile(std::string(NITRO_ONNX_TEXT_JIEBA_DICT_DIR) + "/jieba.dict.utf8")) ==
          SpellDatasetStatus::Ok &&
      tables.confusion.load(readFile(std::string(NITRO_ONNX_TEXT_ZH_DICT_DIR) +
                                    "/confusion-zh-hans.bin")) == SpellDatasetStatus::Ok &&
      tables.pinyin.load(readFile(std::string(NITRO_ONNX_TEXT_ZH_DICT_DIR) + "/pinyin.bin")) ==
          SpellDatasetStatus::Ok;
  return tables;
}

// 每千字的建议条数上限，是实测值的闸门，不是质量目标。默认口径下三个语域都必须是 0：
// 单字 OOV 同音候选已改为 opt-in（CjkSpellOptions::unknownCharacterCandidates），
// 打开时才复现 proper-nouns 的 41.9（燚、犇 逐个被标），见 dev/P2-gaps.md §35.3。
constexpr double kBudgetDefault = 0.0;
constexpr double kBudgetOptInNames = 45.0;

struct Measure {
  std::string name;
  size_t characters = 0;
  size_t suggestions = 0;
  double perThousand = 0;
};

Measure measure(const Tables& tables, const std::string& name, const std::string& file,
                CjkSpellOptions options, double budget) {
  Measure out;
  out.name = name;
  const std::vector<std::string> lines = contentLines(readFile(file));
  std::string text;
  for (const auto& line : lines) text += line + "\n";
  out.characters = codePoints(text);

  const SpellResult result =
      checkCjkSpell(tables.lexicon, tables.confusion, &tables.pinyin, text, 5, nullptr, options);
  out.suggestions = result.suggestions.size();
  out.perThousand = out.characters == 0 ? 0 : 1000.0 * double(out.suggestions) / double(out.characters);

  std::printf("corpus %s: %zu chars, %zu suggestions, %.1f per 1000 chars (budget %.0f)\n",
              out.name.c_str(), out.characters, out.suggestions, out.perThousand, budget);
  for (const auto& suggestion : result.suggestions) {
    std::printf("  [%d,%d) %s ->", suggestion.start, suggestion.end, suggestion.original.c_str());
    for (const auto& candidate : suggestion.candidates) {
      std::printf(" %s", candidate.text.c_str());
    }
    std::printf("\n");
  }
  return out;
}

bool proposes(const SpellResult& result, const std::string& expected) {
  for (const auto& suggestion : result.suggestions) {
    for (const auto& candidate : suggestion.candidates) {
      if (candidate.text == expected) return true;
    }
  }
  return false;
}

// 两组清单共用一条流水线：caught 计数，quiet 计数，两边都由调用方断言。
struct TypoRun {
  size_t rows = 0;
  size_t caught = 0;
  size_t noisy = 0;
};

TypoRun runTypos(const Tables& tables, const char* file) {
  TypoRun out;
  const std::vector<std::string> rows =
      contentLines(readFile(std::string(NITRO_ONNX_TEXT_SPELL_CORPUS_DIR) + "/" + file));
  for (const auto& row : rows) {
    const size_t tab = row.find('\t');
    if (tab == std::string::npos) {
      check(false, std::string(file) + " row without a tab: " + row);
      continue;
    }
    const std::string wrong = row.substr(0, tab);
    const std::string right = row.substr(tab + 1);
    const SpellResult result =
        checkCjkSpell(tables.lexicon, tables.confusion, &tables.pinyin, wrong, 5);
    const bool found = proposes(result, right);
    if (found) {
      ++out.caught;
    } else if (!result.suggestions.empty()) {
      ++out.noisy;
    }
    std::printf("%s %s -> %s: %s\n", file, wrong.c_str(), right.c_str(), found ? "caught" : "quiet");
  }
  out.rows = rows.size();
  std::printf("%s: %zu/%zu caught, %zu noisy\n", file, out.caught, out.rows, out.noisy);
  return out;
}

}  // namespace

int main() {
  const Tables tables = loadTables();
  check(tables.ok, "the packaged tables load");
  if (!tables.ok) return 1;

  const std::string dir(NITRO_ONNX_TEXT_SPELL_CORPUS_DIR);
  // 默认口径：不传 options，三个语域都必须安静。
  const std::vector<Measure> defaults = {
      measure(tables, "proper-nouns/default", dir + "/proper-nouns.txt", {}, kBudgetDefault),
      measure(tables, "technical/default", dir + "/technical.txt", {}, kBudgetDefault),
      measure(tables, "prose/default", dir + "/prose.txt", {}, kBudgetDefault),
  };
  for (const Measure& entry : defaults) {
    check(entry.characters > 0, "corpus " + entry.name + " is not empty");
    check(entry.perThousand <= kBudgetDefault,
          "corpus " + entry.name + " stays under the false-positive budget: " +
              std::to_string(entry.perThousand) + " per 1000 chars");
  }

  // 打开开关：姓名语料复现 41.9/1000 的已知代价，散文与技术文本不受影响——这正是
  // 把它做成 opt-in 而不是删掉的依据。
  CjkSpellOptions optIn;
  optIn.unknownCharacterCandidates = true;
  const std::vector<Measure> flagged = {
      measure(tables, "proper-nouns/opt-in", dir + "/proper-nouns.txt", optIn, kBudgetOptInNames),
      measure(tables, "technical/opt-in", dir + "/technical.txt", optIn, kBudgetDefault),
      measure(tables, "prose/opt-in", dir + "/prose.txt", optIn, kBudgetDefault),
  };
  for (const Measure& entry : flagged) {
    check(entry.perThousand <= (entry.name.rfind("proper-nouns", 0) == 0 ? kBudgetOptInNames : kBudgetDefault),
          "corpus " + entry.name + " stays under its opt-in budget: " +
              std::to_string(entry.perThousand) + " per 1000 chars");
  }
  check(flagged[0].suggestions > 0, "the opt-in switch still reproduces the name-character cost");

  const TypoRun recoverable = runTypos(tables, "typos-recoverable.tsv");
  check(recoverable.rows > 0, "the recoverable list is not empty");
  check(recoverable.caught == recoverable.rows, "every recoverable typo is caught");
  check(recoverable.noisy == 0, "a recoverable typo does not produce a wrong suggestion instead");

  const TypoRun curated = runTypos(tables, "typos-curated.tsv");
  check(curated.rows > 0, "the curated list is not empty");
  check(curated.caught == curated.rows, "every curated row still fires");

  const TypoRun undecidable = runTypos(tables, "typos-undecidable.tsv");
  check(undecidable.rows > 0, "the undecidable list is not empty");
  check(undecidable.caught == 0 && undecidable.noisy == 0,
        "a homophone pair whose two sides are both words stays silent");

  if (g_failures == 0) std::printf("cjk_spell_corpus_test: all checks passed\n");
  return g_failures == 0 ? 0 : 1;
}