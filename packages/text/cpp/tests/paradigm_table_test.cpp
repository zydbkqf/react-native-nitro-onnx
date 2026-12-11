// Reads dict/en/paradigm.bin the way the runtime will, and checks the invariants
// that keep the table and the rules from becoming two answers to one question.
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "TextErrors.hpp"
#include "morph/EnMorphRules.hpp"
#include "morph/ParadigmTable.hpp"

namespace {

using namespace nitro::onnx::text;
using namespace nitro::onnx::text::morph;

int failures = 0;

void expectEq(std::string_view what, std::string_view actual, std::string_view expected) {
  if (actual == expected) return;
  std::fprintf(stderr, "FAIL %.*s: got \"%.*s\", want \"%.*s\"\n", static_cast<int>(what.size()), what.data(),
               static_cast<int>(actual.size()), actual.data(), static_cast<int>(expected.size()),
               expected.data());
  ++failures;
}

void expectTrue(std::string_view what, bool value) {
  if (value) return;
  std::fprintf(stderr, "FAIL %.*s\n", static_cast<int>(what.size()), what.data());
  ++failures;
}

std::string readFile(const char* path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    std::fprintf(stderr, "cannot open %s\n", path);
    std::exit(2);
  }
  std::ostringstream buffer;
  buffer << input.rdbuf();
  return buffer.str();
}

std::string joined(const std::vector<std::string_view>& forms) {
  std::string out;
  for (const auto& form : forms) {
    if (!out.empty()) out.push_back(',');
    out.append(form);
  }
  return out;
}

/** The rule output for a slot, in the same units the table stores. */
std::string ruleOutput(std::string_view lemma, MorphSlot slot) {
  switch (slot) {
    case MorphSlot::Plural:
      return pluralize(lemma);
    case MorphSlot::Past:
    case MorphSlot::PastPart:
      return pastTense(lemma);
    case MorphSlot::PresPart:
      return presentParticiple(lemma);
    case MorphSlot::ThirdSg:
      return thirdPerson(lemma);
    case MorphSlot::Cmp:
      return comparative(lemma);
    case MorphSlot::Sup:
      return superlative(lemma);
  }
  return {};
}

/** Hand-built file so a corruption test can name the exact field. */
struct BinaryBuilder {
  std::string pool;
  struct FormRef {
    std::uint32_t offset;
    std::uint16_t length;
  };
  struct Slot {
    std::uint8_t id;
    std::vector<FormRef> forms;
  };
  struct Entry {
    std::uint32_t lemmaOffset;
    std::uint16_t lemmaLength;
    std::uint8_t pos;
    std::vector<Slot> slots;
  };
  std::vector<Entry> entries;

  std::uint32_t intern(const std::string& text) {
    const auto offset = static_cast<std::uint32_t>(pool.size());
    pool.append(text);
    return offset;
  }

  FormRef ref(const std::string& text) {
    return {intern(text), static_cast<std::uint16_t>(text.size())};
  }

  void add(std::string_view lemma, MorphPos pos, std::vector<Slot> slots) {
    const std::uint32_t offset = intern(std::string(lemma));
    entries.push_back({offset, static_cast<std::uint16_t>(lemma.size()), static_cast<std::uint8_t>(pos),
                       std::move(slots)});
  }

  std::string build() const {
    std::string out = "NPD1";
    const auto push32 = [&out](std::uint32_t value) {
      for (int i = 0; i < 4; ++i) out.push_back(static_cast<char>((value >> (8 * i)) & 0xFF));
    };
    const auto push16 = [&out](std::uint16_t value) {
      out.push_back(static_cast<char>(value & 0xFF));
      out.push_back(static_cast<char>((value >> 8) & 0xFF));
    };
    push32(static_cast<std::uint32_t>(entries.size()));
    push32(static_cast<std::uint32_t>(pool.size()));
    out.append(pool);
    for (const Entry& entry : entries) {
      push32(entry.lemmaOffset);
      push16(entry.lemmaLength);
      out.push_back(static_cast<char>(entry.pos));
      out.push_back(static_cast<char>(entry.slots.size()));
      for (const Slot& slot : entry.slots) {
        out.push_back(static_cast<char>(slot.id));
        out.push_back(static_cast<char>(slot.forms.size()));
        for (const FormRef& form : slot.forms) {
          push32(form.offset);
          push16(form.length);
        }
      }
    }
    return out;
  }
};

void expectCorrupt(std::string_view what, const std::string& bytes) {
  try {
    (void)ParadigmTable::parse(bytes, "test.bin");
  } catch (const TextException& error) {
    if (error.code() != TextErrorCode::ConfigInvalid) {
      std::fprintf(stderr, "FAIL %.*s: wrong code for %s\n", static_cast<int>(what.size()), what.data(),
                   error.what());
      ++failures;
    }
    return;
  }
  std::fprintf(stderr, "FAIL %.*s: accepted a corrupt file\n", static_cast<int>(what.size()), what.data());
  ++failures;
}

}  // namespace

int main() {
  const std::string bytes = readFile(NITRO_ONNX_TEXT_PARADIGM_BIN);
  const ParadigmTable table = ParadigmTable::parse(bytes);

  expectTrue("table is loaded", table.loaded());
  expectEq("entry count", std::to_string(table.size()), "225");

  // Golden lookups: one per pos, plus the two quirks that matter.
  expectEq("go/Past", joined(table.forms("go", MorphPos::Verb, MorphSlot::Past)), "went");
  expectEq("go/PastPart", joined(table.forms("go", MorphPos::Verb, MorphSlot::PastPart)), "gone");
  expectEq("be/Past", joined(table.forms("be", MorphPos::Verb, MorphSlot::Past)), "was,were");
  expectEq("be/PresPart", joined(table.forms("be", MorphPos::Verb, MorphSlot::PresPart)), "being");
  expectEq("mouse/Plural", joined(table.forms("mouse", MorphPos::Noun, MorphSlot::Plural)), "mice");
  expectEq("sheep/Plural", joined(table.forms("sheep", MorphPos::Noun, MorphSlot::Plural)), "sheep");
  expectEq("good/Cmp", joined(table.forms("good", MorphPos::Adjective, MorphSlot::Cmp)), "better");
  expectEq("far/Cmp", joined(table.forms("far", MorphPos::Adjective, MorphSlot::Cmp)), "farther,further");

  // Misses must be empty, not a fallback to the rules: whether a miss means
  // "regular" or "nothing stored" is the caller's decision.
  expectTrue("unknown lemma", table.forms("zebra", MorphPos::Noun, MorphSlot::Plural).empty());
  expectTrue("wrong pos", table.forms("go", MorphPos::Noun, MorphSlot::Plural).empty());
  expectTrue("slot not stored", table.forms("go", MorphPos::Verb, MorphSlot::PresPart).empty());
  expectTrue("slot not valid for pos", table.forms("go", MorphPos::Verb, MorphSlot::Cmp).empty());

  // Reverse lookup is what analyze() will need.
  const auto left = table.lemmasOf("left");
  expectTrue("left resolves", left.size() == 1);
  if (!left.empty()) {
    expectEq("left lemma", left[0].first, "leave");
    expectTrue("left pos", left[0].second == MorphPos::Verb);
  }
  const auto better = table.lemmasOf("better");
  expectTrue("better has two lemmas", better.size() == 2);
  if (better.size() == 2) {
    expectEq("better[0]", better[0].first, "good");
    expectEq("better[1]", better[1].first, "well");
  }
  expectTrue("unknown form", table.lemmasOf("zebraed").empty());

  // The core invariant: no stored slot repeats a rule output. If this fails, the
  // table has grown a second copy of the rules and the two will diverge.
  std::size_t slots = 0;
  for (const auto& entry : table.entries()) {
    for (const auto& [slot, forms] : entry.slots) {
      ++slots;
      for (const std::string_view form : forms) {
        const std::string expected = ruleOutput(entry.lemma, slot);
        if (std::string(form) == expected) {
          std::fprintf(stderr, "FAIL table slot %.*s/%s repeats the rule output \"%s\"\n",
                       static_cast<int>(entry.lemma.size()), entry.lemma.data(),
                       std::string(morphSlotName(slot)).c_str(), expected.c_str());
          ++failures;
        }
      }
    }
  }
  expectEq("slot groups", std::to_string(slots), "368");

  // Corruption: each case names one structural rule.
  const BinaryBuilder base = [] {
    BinaryBuilder builder;
    builder.add("goose", MorphPos::Noun, {{{0, {builder.ref("goose"), builder.ref("geese")}}}});
    return builder;
  }();

  const std::string good = base.build();
  try {
    const ParadigmTable small = ParadigmTable::parse(good);
    expectEq("hand-built table loads", joined(small.forms("goose", MorphPos::Noun, MorphSlot::Plural)),
             "goose,geese");
  } catch (const TextException& error) {
    std::fprintf(stderr, "FAIL hand-built table rejected: %s\n", error.what());
    ++failures;
  }

  expectCorrupt("empty file", std::string());
  expectCorrupt("bad magic", std::string("XXXX") + good.substr(4));
  expectCorrupt("truncated header", good.substr(0, 8));
  expectCorrupt("trailing bytes", good + "x");
  expectCorrupt("truncated entry", good.substr(0, good.size() - 1));

  {
    // Entry order is the contract binary search relies on.
    BinaryBuilder unsorted = base;
    unsorted.add("aardvark", MorphPos::Noun, {{{0, {unsorted.ref("aardvark"), unsorted.ref("aardvarks")}}}});
    expectCorrupt("unsorted entries", unsorted.build());
  }
  {
    BinaryBuilder duplicate = base;
    duplicate.entries.push_back(duplicate.entries.front());
    expectCorrupt("duplicate lemma/pos", duplicate.build());
  }
  {
    BinaryBuilder twice = base;
    twice.entries.front().slots.push_back({0, twice.entries.front().slots.front().forms});
    expectCorrupt("repeated slot", twice.build());
  }
  {
    // A verb has four slots; five groups cannot be anything but corruption.
    BinaryBuilder tooMany;
    tooMany.add("run", MorphPos::Verb, {{{0, {tooMany.ref("ran")}},
                                         {1, {tooMany.ref("run")}},
                                         {2, {tooMany.ref("running")}},
                                         {3, {tooMany.ref("runs")}},
                                         {0, {tooMany.ref("runned")}}}});
    expectCorrupt("too many slot groups", tooMany.build());
  }
  {
    BinaryBuilder badSlot = base;
    badSlot.entries.front().slots.front().id = 3;  // only Plural exists for nouns
    expectCorrupt("slot id outside pos", badSlot.build());
  }
  {
    BinaryBuilder outside = base;
    outside.entries.front().slots.front().forms.front().offset = 4096;
    expectCorrupt("form outside pool", outside.build());
  }
  {
    BinaryBuilder emptyForms = base;
    emptyForms.entries.front().slots.front().forms.clear();
    emptyForms.entries.front().slots.front().id = 0;
    expectCorrupt("empty form list", emptyForms.build());
  }
  {
    BinaryBuilder emptyLemma = base;
    emptyLemma.entries.front().slots.front().forms.front().length = 0;
    expectCorrupt("zero-length form", emptyLemma.build());
  }

  if (failures != 0) {
    std::fprintf(stderr, "paradigm_table_test: %d failure(s)\n", failures);
    return 1;
  }
  std::printf("paradigm_table_test: %zu entries, %zu slot groups OK\n", table.size(), slots);
  return 0;
}