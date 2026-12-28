#include "morph/ParadigmTable.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

#include "TextErrors.hpp"

namespace nitro::onnx::text::morph {
namespace {

constexpr char kMagic[] = {'N', 'P', 'D', '1'};
constexpr std::size_t kHeaderBytes = 12;  // magic + entry count + pool size
// A table with a million entries would not be this format's problem to solve.
// The cap keeps a corrupt entry count from turning into a huge allocation
// before the first structural check runs.
constexpr std::uint32_t kMaxEntries = 1'000'000;

std::uint32_t readU32(std::string_view bytes, std::size_t at) {
  std::uint32_t value = 0;
  for (int i = 0; i < 4; ++i) value |= static_cast<std::uint32_t>(static_cast<unsigned char>(bytes[at + i])) << (8 * i);
  return value;
}

std::uint16_t readU16(std::string_view bytes, std::size_t at) {
  return static_cast<std::uint16_t>(static_cast<unsigned char>(bytes[at]) |
                                    (static_cast<unsigned char>(bytes[at + 1]) << 8));
}

/** File order of slots inside one pos, as slot ids. */
constexpr MorphSlot kNounSlots[] = {MorphSlot::Plural};
constexpr MorphSlot kVerbSlots[] = {MorphSlot::Past, MorphSlot::PastPart, MorphSlot::PresPart, MorphSlot::ThirdSg};
constexpr MorphSlot kAdjectiveSlots[] = {MorphSlot::Cmp, MorphSlot::Sup};

std::size_t slotCountOf(MorphPos pos) {
  switch (pos) {
    case MorphPos::Noun:
      return std::size(kNounSlots);
    case MorphPos::Verb:
      return std::size(kVerbSlots);
    case MorphPos::Adjective:
      return std::size(kAdjectiveSlots);
  }
  return 0;
}

bool slotFromIndex(MorphPos pos, std::size_t index, MorphSlot& out) {
  const std::size_t count = slotCountOf(pos);
  if (index >= count) return false;
  switch (pos) {
    case MorphPos::Noun:
      out = kNounSlots[index];
      return true;
    case MorphPos::Verb:
      out = kVerbSlots[index];
      return true;
    case MorphPos::Adjective:
      out = kAdjectiveSlots[index];
      return true;
  }
  return false;
}

bool indexOfSlot(MorphPos pos, MorphSlot slot, std::size_t& out) {
  const std::size_t count = slotCountOf(pos);
  for (std::size_t i = 0; i < count; ++i) {
    MorphSlot candidate{};
    if (slotFromIndex(pos, i, candidate) && candidate == slot) {
      out = i;
      return true;
    }
  }
  return false;
}

[[noreturn]] void corrupt(std::string_view what, std::string detail) {
  throw TextException(TextErrorCode::ConfigInvalid, std::string(what) + ": " + std::move(detail));
}

}  // namespace

std::string_view morphPosName(MorphPos pos) {
  switch (pos) {
    case MorphPos::Noun:
      return "N";
    case MorphPos::Verb:
      return "V";
    case MorphPos::Adjective:
      return "A";
  }
  return "?";
}

std::string_view morphSlotName(MorphSlot slot) {
  switch (slot) {
    case MorphSlot::Plural:
      return "Plural";
    case MorphSlot::Past:
      return "Past";
    case MorphSlot::PastPart:
      return "PastPart";
    case MorphSlot::PresPart:
      return "PresPart";
    case MorphSlot::ThirdSg:
      return "ThirdSg";
    case MorphSlot::Cmp:
      return "Cmp";
    case MorphSlot::Sup:
      return "Sup";
  }
  return "?";
}

bool posHasSlot(MorphPos pos, MorphSlot slot) {
  std::size_t ignored = 0;
  return indexOfSlot(pos, slot, ignored);
}

ParadigmTable ParadigmTable::parse(std::string_view bytes, std::string_view what) {
  if (bytes.size() < kHeaderBytes) corrupt(what, "shorter than the 12-byte header");
  if (std::memcmp(bytes.data(), kMagic, sizeof(kMagic)) != 0) corrupt(what, "bad magic, expected NPD1");

  const std::uint32_t entryCount = readU32(bytes, 4);
  const std::uint32_t poolSize = readU32(bytes, 8);
  if (entryCount == 0) corrupt(what, "no entries; ship the rules alone instead of an empty table");
  if (entryCount > kMaxEntries) corrupt(what, "entry count " + std::to_string(entryCount) + " is implausible");
  if (kHeaderBytes + poolSize > bytes.size()) {
    corrupt(what, "pool of " + std::to_string(poolSize) + " bytes runs past the end of the file");
  }

  ParadigmTable table;
  table.bytes_.assign(bytes.substr(kHeaderBytes, poolSize));
  table.records_.reserve(entryCount);

  std::size_t cursor = kHeaderBytes + poolSize;
  for (std::uint32_t index = 0; index < entryCount; ++index) {
    const std::string where = std::string(what) + ": entry " + std::to_string(index);
    if (cursor + 8 > bytes.size()) corrupt(what, "entry " + std::to_string(index) + " header is truncated");

    Record record;
    record.lemmaOffset = readU32(bytes, cursor);
    record.lemmaLength = readU16(bytes, cursor + 4);
    const auto posByte = static_cast<unsigned char>(bytes[cursor + 6]);
    const auto slotCount = static_cast<unsigned char>(bytes[cursor + 7]);
    cursor += 8;

    if (posByte > 2) corrupt(what, "entry " + std::to_string(index) + ": pos byte " + std::to_string(posByte));
    record.pos = static_cast<MorphPos>(posByte);
    if (record.lemmaLength == 0) corrupt(what, "entry " + std::to_string(index) + ": empty lemma");
    // Guard the sum on 32-bit builds: offset + length must not wrap past size_t.
    if (record.lemmaOffset > poolSize ||
        record.lemmaLength > poolSize - record.lemmaOffset) {
      corrupt(what, "entry " + std::to_string(index) + ": lemma slice is outside the pool");
    }
    // Only the slots with stored forms are written, so a partial group set is
    // normal; more groups than the pos has slots is not.
    if (slotCount == 0 || slotCount > slotCountOf(record.pos)) {
      corrupt(where, "has " + std::to_string(slotCount) + " slot group(s), pos " +
                         std::string(morphPosName(record.pos)) + " has " +
                         std::to_string(slotCountOf(record.pos)) + " slot(s)");
    }

    int previousSlot = -1;
    for (unsigned s = 0; s < slotCount; ++s) {
      if (cursor + 2 > bytes.size()) corrupt(where, "slot header is truncated");
      const auto slotId = static_cast<unsigned char>(bytes[cursor]);
      const auto formCount = static_cast<unsigned char>(bytes[cursor + 1]);
      cursor += 2;

      // Slots are stored in ascending id order, which doubles as the check that
      // no slot appears twice.
      if (static_cast<int>(slotId) <= previousSlot) {
        corrupt(where, "slot id " + std::to_string(slotId) + " is repeated or out of order");
      }
      previousSlot = static_cast<int>(slotId);
      MorphSlot slot{};
      if (!slotFromIndex(record.pos, slotId, slot)) {
        corrupt(where, "slot id " + std::to_string(slotId) + " does not exist for pos " +
                           std::string(morphPosName(record.pos)));
      }
      if (formCount == 0) corrupt(where, std::string(morphSlotName(slot)) + " has no forms");

      auto& refs = record.slots[slotId];
      refs.reserve(formCount);
      for (unsigned f = 0; f < formCount; ++f) {
        if (cursor + 6 > bytes.size()) corrupt(where, "form reference is truncated");
        FormRef ref;
        ref.offset = readU32(bytes, cursor);
        ref.length = readU16(bytes, cursor + 4);
        cursor += 6;
        if (ref.length == 0) corrupt(where, std::string(morphSlotName(slot)) + " has an empty form");
        // Guard against the 32-bit offset + length wrapping the size_t bound.
        if (ref.offset > poolSize || ref.length > poolSize - ref.offset) {
          corrupt(where, std::string(morphSlotName(slot)) + " form is outside the pool");
        }
        refs.push_back(ref);
      }
    }

    if (!table.records_.empty()) {
      const Record& previous = table.records_.back();
      const std::string_view previousLemma = std::string_view(table.bytes_).substr(previous.lemmaOffset,
                                                                                  previous.lemmaLength);
      const std::string_view lemma = std::string_view(table.bytes_).substr(record.lemmaOffset, record.lemmaLength);
      const int order = previousLemma == lemma ? (static_cast<int>(previous.pos) < static_cast<int>(record.pos)
                                                      ? -1
                                                      : 1)
                                               : (previousLemma < lemma ? -1 : 1);
      if (order >= 0) {
        corrupt(what, "entries are not strictly sorted at " + std::string(lemma) + "/" +
                          std::string(morphPosName(record.pos)) + "; lookup binary-searches this file");
      }
    }
    table.records_.push_back(std::move(record));
  }

  if (cursor != bytes.size()) {
    corrupt(what, std::to_string(bytes.size() - cursor) + " trailing byte(s) after the last entry");
  }

  // Reverse index: form -> records. Duplicated forms within one entry collapse to
  // one record index, so "read" (Past and PastPart) reports read/V once; the
  // caller asks for the slot separately.
  std::vector<std::pair<std::string, std::vector<std::uint32_t>>> reverse;
  for (std::uint32_t index = 0; index < table.records_.size(); ++index) {
    const Record& record = table.records_[index];
    const std::size_t slotTotal = slotCountOf(record.pos);
    for (std::size_t s = 0; s < slotTotal; ++s) {
      for (const FormRef& ref : record.slots[s]) {
        const std::string form(table.bytes_.substr(ref.offset, ref.length));
        auto found = std::lower_bound(reverse.begin(), reverse.end(), form,
                                      [](const auto& item, const std::string& key) { return item.first < key; });
        if (found == reverse.end() || found->first != form) {
          reverse.insert(found, {form, {}});
          found = std::lower_bound(reverse.begin(), reverse.end(), form,
                                   [](const auto& item, const std::string& key) { return item.first < key; });
        }
        if (std::find(found->second.begin(), found->second.end(), index) == found->second.end()) {
          found->second.push_back(index);
        }
      }
    }
  }
  table.reverse_ = std::move(reverse);
  return table;
}

std::string_view ParadigmTable::slotAt(const FormRef& ref) const {
  return std::string_view(bytes_).substr(ref.offset, ref.length);
}

std::vector<std::string_view> ParadigmTable::forms(std::string_view lemma, MorphPos pos,
                                                   MorphSlot slot) const {
  std::vector<std::string_view> views;
  std::size_t slotIndex = 0;
  if (!indexOfSlot(pos, slot, slotIndex)) return views;

  // Binary search over (lemma, pos).
  std::size_t low = 0;
  std::size_t high = records_.size();
  while (low < high) {
    const std::size_t mid = low + (high - low) / 2;
    const Record& record = records_[mid];
    const std::string_view midLemma = std::string_view(bytes_).substr(record.lemmaOffset, record.lemmaLength);
    const bool before = midLemma < lemma || (midLemma == lemma && static_cast<int>(record.pos) < static_cast<int>(pos));
    if (before) {
      low = mid + 1;
    } else {
      high = mid;
    }
  }
  if (low >= records_.size()) return views;

  const Record& record = records_[low];
  const std::string_view foundLemma = std::string_view(bytes_).substr(record.lemmaOffset, record.lemmaLength);
  if (foundLemma != lemma || record.pos != pos) return views;

  // Rebuilt on every call rather than cached in the table: a cached
  // vector<string_view> would dangle as soon as the table is moved, and this path
  // runs once per generated slot, not per token.
  const std::vector<FormRef>& refs = record.slots[slotIndex];
  views.reserve(refs.size());
  for (const FormRef& ref : refs) views.push_back(slotAt(ref));
  return views;
}

bool ParadigmTable::hasLemma(std::string_view lemma) const {
  std::size_t low = 0;
  std::size_t high = records_.size();
  while (low < high) {
    const std::size_t mid = low + (high - low) / 2;
    const Record& record = records_[mid];
    const std::string_view midLemma = std::string_view(bytes_).substr(record.lemmaOffset, record.lemmaLength);
    if (midLemma < lemma) {
      low = mid + 1;
    } else {
      high = mid;
    }
  }
  if (low >= records_.size()) return false;
  const Record& record = records_[low];
  return std::string_view(bytes_).substr(record.lemmaOffset, record.lemmaLength) == lemma;
}

std::vector<std::pair<std::string, MorphPos>> ParadigmTable::lemmasOf(std::string_view form) const {
  std::vector<std::pair<std::string, MorphPos>> out;
  auto found = std::lower_bound(reverse_.begin(), reverse_.end(), form,
                                [](const auto& item, std::string_view key) { return item.first < key; });
  if (found == reverse_.end() || found->first != form) return out;
  for (const std::uint32_t index : found->second) {
    const Record& record = records_[index];
    out.emplace_back(std::string(std::string_view(bytes_).substr(record.lemmaOffset, record.lemmaLength)),
                     record.pos);
  }
  // Record order is already (lemma, pos); sort anyway so the contract does not
  // depend on how the reverse index happened to be built.
  std::sort(out.begin(), out.end());
  out.erase(std::unique(out.begin(), out.end()), out.end());
  return out;
}

std::vector<ParadigmTable::EntryView> ParadigmTable::entries() const {
  std::vector<EntryView> out;
  out.reserve(records_.size());
  for (const Record& record : records_) {
    EntryView view;
    view.lemma = std::string_view(bytes_).substr(record.lemmaOffset, record.lemmaLength);
    view.pos = record.pos;
    const std::size_t slotTotal = slotCountOf(record.pos);
    for (std::size_t s = 0; s < slotTotal; ++s) {
      if (record.slots[s].empty()) continue;
      MorphSlot slot{};
      slotFromIndex(record.pos, s, slot);
      std::vector<std::string_view> forms;
      forms.reserve(record.slots[s].size());
      for (const FormRef& ref : record.slots[s]) forms.push_back(slotAt(ref));
      view.slots.emplace_back(slot, std::move(forms));
    }
    out.push_back(std::move(view));
  }
  return out;
}

}  // namespace nitro::onnx::text::morph