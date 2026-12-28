#include "NgramReader.hpp"

#include <algorithm>
#include <cstring>
#include <map>
#include <set>
#include <unordered_map>

#include "base/utf8_offset.hpp"

namespace nitro::onnx::text {
namespace {

constexpr std::uint32_t kHeaderSize = 48;
constexpr std::uint32_t kEntrySize = 16;
constexpr std::uint32_t kUnigramSize = 16;
constexpr std::uint32_t kBigramSize = 20;
constexpr std::uint32_t kTrigramSize = 24;

struct Cursor {
  std::string_view bytes;
  size_t pos = 0;

  bool need(size_t n) const { return pos + n <= bytes.size(); }

  std::uint32_t u32(std::uint32_t& out) {
    if (!need(4)) return false;
    std::memcpy(&out, bytes.data() + pos, 4);
    pos += 4;
    return true;
  }

  std::uint64_t u64(std::uint64_t& out) {
    if (!need(8)) return false;
    std::memcpy(&out, bytes.data() + pos, 8);
    pos += 8;
    return true;
  }

  float f32(float& out) {
    if (!need(4)) return false;
    std::memcpy(&out, bytes.data() + pos, 4);
    pos += 4;
    return true;
  }

  std::uint16_t u16(std::uint16_t& out) {
    if (!need(2)) return false;
    std::memcpy(&out, bytes.data() + pos, 2);
    pos += 2;
    return true;
  }

  bool slice(std::uint32_t length, std::string_view& out) {
    if (!need(length)) return false;
    out = bytes.substr(pos, length);
    pos += length;
    return true;
  }
};

NgramStatus fail(NgramStatus status, std::string* error, const std::string& detail) {
  if (error) *error = detail;
  return status;
}

NgramStatus loadFailed(std::string* error, const std::string& detail) {
  return fail(NgramStatus::ModelLoadFailed, error, detail);
}

bool finite(float value) { return std::isfinite(value); }

unsigned char byteAt(std::string_view bytes, size_t pos) {
  return static_cast<unsigned char>(bytes[pos]);
}

/** u8 flag plus three zero pad bytes. */
bool flagAndPad(std::string_view bytes, size_t pos, bool& flag) {
  if (byteAt(bytes, pos) > 1) return false;
  if (byteAt(bytes, pos + 1) != 0 || byteAt(bytes, pos + 2) != 0 || byteAt(bytes, pos + 3) != 0) return false;
  flag = byteAt(bytes, pos) != 0;
  return true;
}

struct Section {
  std::uint32_t kind = 0;
  std::uint32_t offset = 0;
  std::uint32_t length = 0;
  std::uint32_t count = 0;
};

bool decodeUnkId(const std::string& value, std::uint32_t& out) {
  if (value.empty() || value.size() > 10) return false;
  std::uint64_t parsed = 0;
  for (char c : value) {
    if (c < '0' || c > '9') return false;
    parsed = parsed * 10 + static_cast<std::uint64_t>(c - '0');
    if (parsed > 0xffffffffull) return false;
  }
  out = static_cast<std::uint32_t>(parsed);
  return true;
}

bool isHex16(const std::string& value) {
  if (value.size() != 16) return false;
  for (char c : value) {
    const bool digit = c >= '0' && c <= '9';
    const bool lower = c >= 'a' && c <= 'f';
    if (!digit && !lower) return false;
  }
  return true;
}

}  // namespace

NgramStatus parseNgram1(std::string_view bytes, NgramModel& out, std::string* error) {
  out = NgramModel{};

  if (bytes.size() < kHeaderSize) return loadFailed(error, "file shorter than the 48-byte header");
  Cursor header{bytes, 0};
  std::uint32_t magic = 0;
  if (!header.need(4)) return loadFailed(error, "truncated magic");
  std::memcpy(&magic, bytes.data(), 4);
  if (magic != 0x314d474e) return loadFailed(error, "magic is not NGM1");
  header.pos = 4;

  std::uint16_t version = 0, headerSize = 0, flags = 0;
  std::uint32_t vocabSize = 0, sectionCount = 0, directoryOffset = 0, fileSize = 0;
  std::uint64_t vocabHash = 0;
  std::uint32_t reserved0 = 0, reserved1 = 0;
  float unkLog10 = 0.0f;
  if (!header.u16(version) || !header.u16(headerSize)) return loadFailed(error, "truncated header");
  const std::uint8_t endianness = byteAt(bytes, header.pos);
  const std::uint8_t order = byteAt(bytes, header.pos + 1);
  header.pos += 2;
  if (!header.u16(flags) || !header.u32(vocabSize) || !header.u64(vocabHash) || !header.f32(unkLog10) ||
      !header.u32(sectionCount) || !header.u32(directoryOffset) || !header.u32(fileSize) ||
      !header.u32(reserved0) || !header.u32(reserved1)) {
    return loadFailed(error, "truncated header");
  }
  if (version != 1) return loadFailed(error, "unsupported version");
  if (headerSize != kHeaderSize) return loadFailed(error, "headerSize must be 48");
  if (endianness != 0) return loadFailed(error, "unsupported endianness");
  if (order < 1 || order > 3) return loadFailed(error, "order must be 1..3");
  if (flags & ~1u) return loadFailed(error, "unknown flag bits");
  if (order == 3 && (flags & 1u) == 0) return loadFailed(error, "order 3 requires the trigram flag");
  if (order != 3 && (flags & 1u) != 0) return loadFailed(error, "trigram flag set without order 3");
  if (vocabSize == 0) return loadFailed(error, "vocabulary must not be empty");
  if (!finite(unkLog10)) return loadFailed(error, "unkLog10 is not finite");
  if (directoryOffset != kHeaderSize) return loadFailed(error, "directory must start at 48");
  if (fileSize != bytes.size()) return loadFailed(error, "fileSize does not match the bytes");
  if (reserved0 != 0 || reserved1 != 0) return loadFailed(error, "reserved header bytes must be zero");
  if (sectionCount < 3) return loadFailed(error, "missing required sections");

  const size_t directoryEnd = static_cast<size_t>(kHeaderSize) + static_cast<size_t>(sectionCount) * kEntrySize;
  if (directoryEnd > bytes.size()) return loadFailed(error, "directory overruns the file");

  std::map<std::uint32_t, Section> sections;
  Cursor dir{bytes, kHeaderSize};
  for (std::uint32_t i = 0; i < sectionCount; ++i) {
    std::uint32_t kind = 0, offset = 0, length = 0, count = 0, pad = 0;
    // Layout: kind u8 + pad3 + offset u32 + length u32 + count u32.
    if (!dir.need(4)) return loadFailed(error, "truncated directory entry");
    kind = static_cast<std::uint8_t>(bytes[dir.pos]);
    std::memcpy(&pad, bytes.data() + dir.pos + 1, 3);
    dir.pos += 4;
    if (pad != 0) return loadFailed(error, "directory padding must be zero");
    if (!dir.u32(offset) || !dir.u32(length) || !dir.u32(count)) {
      return loadFailed(error, "truncated directory entry");
    }
    if (kind < 1 || kind > 5) return loadFailed(error, "unknown section kind");
    if (sections.count(kind) != 0) return loadFailed(error, "duplicate section kind");
    sections[kind] = Section{kind, offset, length, count};
  }

  if (sections.count(1) == 0 || sections.count(2) == 0 || sections.count(3) == 0) {
    return loadFailed(error, "metadata, vocab and unigrams are mandatory");
  }
  if (order >= 2 && sections.count(4) == 0) return loadFailed(error, "order 2 needs a bigram section");
  if (order >= 3 && sections.count(5) == 0) return loadFailed(error, "order 3 needs a trigram section");
  if (order < 2 && sections.count(4) != 0) return loadFailed(error, "bigram section without order 2");
  if (order < 3 && sections.count(5) != 0) return loadFailed(error, "trigram section without order 3");

  std::vector<Section> ordered;
  ordered.reserve(sections.size());
  for (const auto& pair : sections) ordered.push_back(pair.second);
  std::sort(ordered.begin(), ordered.end(), [](const Section& a, const Section& b) { return a.offset < b.offset; });

  size_t previousEnd = directoryEnd;
  for (const Section& section : ordered) {
    if (section.offset < directoryEnd) return loadFailed(error, "section overlaps the directory");
    if (section.offset % 8 != 0) return loadFailed(error, "section offset is not 8-byte aligned");
    if (static_cast<size_t>(section.offset) + section.length > bytes.size()) {
      return loadFailed(error, "section overruns the file");
    }
    if (section.offset < previousEnd) return loadFailed(error, "sections overlap");
    for (size_t i = previousEnd; i < section.offset; ++i) {
      if (bytes[i] != '\0') return loadFailed(error, "section gap is not zero-filled");
    }
    previousEnd = static_cast<size_t>(section.offset) + section.length;
  }
  for (size_t i = previousEnd; i < bytes.size(); ++i) {
    if (bytes[i] != '\0') return loadFailed(error, "trailing bytes after the last section");
  }

  // Metadata: UTF-8 key/value pairs, consumed exactly.
  std::unordered_map<std::string, std::string> metadata;
  {
    const Section& s = sections[1];
    Cursor cursor{bytes.substr(s.offset, s.length), 0};
    while (cursor.pos < cursor.bytes.size()) {
      std::uint16_t keyLength = 0, valueLength = 0;
      std::string_view key, value;
      if (!cursor.u16(keyLength) || keyLength == 0) return loadFailed(error, "metadata key is empty");
      if (!cursor.slice(keyLength, key)) return loadFailed(error, "truncated metadata key");
      if (validateUtf8(key) != OffsetMapStatus::Ok) return loadFailed(error, "metadata key is not UTF-8");
      if (!cursor.u16(valueLength) || !cursor.slice(valueLength, value)) {
        return loadFailed(error, "truncated metadata value");
      }
      if (validateUtf8(value) != OffsetMapStatus::Ok) return loadFailed(error, "metadata value is not UTF-8");
      const std::string keyString(key);
      if (metadata.count(keyString) != 0) return loadFailed(error, "duplicate metadata key");
      metadata[keyString] = std::string(value);
    }
    for (const char* required : {"tokenization", "fingerprint", "fingerprintAlgo", "unkId"}) {
      if (metadata.count(required) == 0) return loadFailed(error, std::string("missing metadata ") + required);
    }
  }

  out.tokenization = metadata["tokenization"];
  out.fingerprint = metadata["fingerprint"];
  out.fingerprintAlgo = metadata["fingerprintAlgo"];
  if (!isHex16(out.fingerprint)) return loadFailed(error, "fingerprint must be 16 lowercase hex digits");
  if (out.fingerprintAlgo != ngramFingerprintAlgo()) {
    return loadFailed(error, "unsupported fingerprintAlgo");
  }
  if (!decodeUnkId(metadata["unkId"], out.unkId)) return loadFailed(error, "unkId is not a u32 decimal");
  if (out.unkId >= vocabSize) return loadFailed(error, "unkId is out of range");

  // Vocab: ids are the index, so a gap or permutation is a broken file.
  {
    const Section& s = sections[2];
    if (s.count != vocabSize) return loadFailed(error, "vocab count must equal vocabSize");
    // Each record carries id u32 + length u32 plus at least one token byte; reject a
    // huge header vocabSize before resizing, so a short section cannot trigger a
    // GB-level allocation.
    constexpr std::uint64_t kMinVocabRecord = 9;
    if (static_cast<std::uint64_t>(vocabSize) * kMinVocabRecord > s.length) {
      return loadFailed(error, "vocab section is too short for the declared vocabulary");
    }
    Cursor cursor{bytes.substr(s.offset, s.length), 0};
    out.vocab.resize(vocabSize);
    std::set<std::string> seen;
    for (std::uint32_t i = 0; i < vocabSize; ++i) {
      std::uint32_t id = 0, byteLength = 0;
      std::string_view token;
      if (!cursor.u32(id) || !cursor.u32(byteLength) || !cursor.slice(byteLength, token)) {
        return loadFailed(error, "truncated vocab record");
      }
      if (id != i) return loadFailed(error, "vocab id does not match its position");
      if (token.empty()) return loadFailed(error, "empty vocab token");
      if (validateUtf8(token) != OffsetMapStatus::Ok) return loadFailed(error, "vocab token is not UTF-8");
      std::string tokenString(token);
      if (!seen.insert(tokenString).second) return loadFailed(error, "duplicate vocab token");
      out.vocab[i] = std::move(tokenString);
    }
    if (cursor.pos != cursor.bytes.size()) return loadFailed(error, "vocab payload has trailing bytes");
    std::uint64_t computed = 0;
    {
      std::string hex = ngramFnv1a64Hex(std::string(bytes.substr(s.offset, s.length)));
      for (char c : hex) {
        computed = (computed << 4) | static_cast<std::uint64_t>(c <= '9' ? c - '0' : c - 'a' + 10);
      }
    }
    if (computed != vocabHash) return loadFailed(error, "vocabHash does not match the vocab payload");
    if (out.vocab[out.unkId] != "<unk>") return loadFailed(error, "<unk> is missing at unkId");
  }

  // Unigrams: one per vocab id, ascending, so the table doubles as an id map.
  {
    const Section& s = sections[3];
    if (s.count != vocabSize) return loadFailed(error, "unigram count must equal vocabSize");
    if (static_cast<std::uint64_t>(s.count) * kUnigramSize != s.length) {
      return loadFailed(error, "unigram section length does not match count");
    }
    Cursor cursor{bytes.substr(s.offset, s.length), 0};
    out.unigrams.resize(s.count);
    for (std::uint32_t i = 0; i < s.count; ++i) {
      NgramUnigram& gram = out.unigrams[i];
      std::uint8_t hasBow = 0;
      if (!cursor.u32(gram.id) || !cursor.f32(gram.log10) || !cursor.f32(gram.bow)) {
        return loadFailed(error, "truncated unigram");
      }
      if (!cursor.need(4)) return loadFailed(error, "truncated unigram");
      bool flag = false;
      if (!flagAndPad(cursor.bytes, cursor.pos, flag)) {
        return loadFailed(error, "unigram hasBow/pad must be 0 or 1 plus three zero bytes");
      }
      hasBow = flag ? 1 : 0;
      cursor.pos += 4;
      gram.hasBow = hasBow != 0;
      if (gram.id != i) return loadFailed(error, "unigram ids must be 0..vocabSize-1 in order");
      if (!finite(gram.log10) || !finite(gram.bow)) return loadFailed(error, "non-finite unigram score");
      if (order == 1 && gram.hasBow) return loadFailed(error, "highest-order unigrams must not carry bow");
    }
    if (cursor.pos != cursor.bytes.size()) return loadFailed(error, "unigram payload has trailing bytes");
  }

  const float unk = out.unigrams[out.unkId].log10;
  if (std::fabs(unk - unkLog10) > 1e-6f) {
    return loadFailed(error, "unkLog10 disagrees with the <unk> unigram");
  }

  if (order >= 2) {
    const Section& s = sections[4];
    if (static_cast<std::uint64_t>(s.count) * kBigramSize != s.length) {
      return loadFailed(error, "bigram section length does not match count");
    }
    Cursor cursor{bytes.substr(s.offset, s.length), 0};
    out.bigrams.resize(s.count);
    std::uint32_t previousCtx = 0, previousId = 0;
    for (std::uint32_t i = 0; i < s.count; ++i) {
      NgramBigram& gram = out.bigrams[i];
      if (!cursor.u32(gram.ctx0) || !cursor.u32(gram.id) || !cursor.f32(gram.log10) ||
          !cursor.f32(gram.bow)) {
        return loadFailed(error, "truncated bigram");
      }
      if (!cursor.need(4)) return loadFailed(error, "truncated bigram");
      bool flag = false;
      if (!flagAndPad(cursor.bytes, cursor.pos, flag)) {
        return loadFailed(error, "bigram hasBow/pad must be 0 or 1 plus three zero bytes");
      }
      gram.hasBow = flag;
      cursor.pos += 4;
      if (gram.ctx0 >= vocabSize || gram.id >= vocabSize) return loadFailed(error, "bigram id out of range");
      if (!finite(gram.log10) || !finite(gram.bow)) return loadFailed(error, "non-finite bigram score");
      if (i > 0 && !(previousCtx < gram.ctx0 || (previousCtx == gram.ctx0 && previousId < gram.id))) {
        return loadFailed(error, "bigrams are not sorted by (ctx0,id)");
      }
      previousCtx = gram.ctx0;
      previousId = gram.id;
      if (order == 2 && gram.hasBow) return loadFailed(error, "highest-order bigrams must not carry bow");
    }
    if (cursor.pos != cursor.bytes.size()) return loadFailed(error, "bigram payload has trailing bytes");
  }

  if (order >= 3) {
    const Section& s = sections[5];
    if (static_cast<std::uint64_t>(s.count) * kTrigramSize != s.length) {
      return loadFailed(error, "trigram section length does not match count");
    }
    Cursor cursor{bytes.substr(s.offset, s.length), 0};
    out.trigrams.resize(s.count);
    std::uint32_t previousCtx0 = 0, previousCtx1 = 0, previousId = 0;
    for (std::uint32_t i = 0; i < s.count; ++i) {
      NgramTrigram& gram = out.trigrams[i];
      if (!cursor.u32(gram.ctx0) || !cursor.u32(gram.ctx1) || !cursor.u32(gram.id) ||
          !cursor.f32(gram.log10) || !cursor.f32(gram.bow)) {
        return loadFailed(error, "truncated trigram");
      }
      if (!cursor.need(4)) return loadFailed(error, "truncated trigram");
      bool flag = false;
      if (!flagAndPad(cursor.bytes, cursor.pos, flag)) {
        return loadFailed(error, "trigram hasBow/pad must be 0 or 1 plus three zero bytes");
      }
      gram.hasBow = flag;
      cursor.pos += 4;
      if (gram.ctx0 >= vocabSize || gram.ctx1 >= vocabSize || gram.id >= vocabSize) {
        return loadFailed(error, "trigram id out of range");
      }
      if (!finite(gram.log10) || !finite(gram.bow)) return loadFailed(error, "non-finite trigram score");
      if (i > 0) {
        const bool ascending = previousCtx0 < gram.ctx0 ||
                               (previousCtx0 == gram.ctx0 &&
                                (previousCtx1 < gram.ctx1 ||
                                 (previousCtx1 == gram.ctx1 && previousId < gram.id)));
        if (!ascending) return loadFailed(error, "trigrams are not sorted by (ctx0,ctx1,id)");
      }
      previousCtx0 = gram.ctx0;
      previousCtx1 = gram.ctx1;
      previousId = gram.id;
      if (gram.hasBow) return loadFailed(error, "highest-order trigrams must not carry bow");
    }
    if (cursor.pos != cursor.bytes.size()) return loadFailed(error, "trigram payload has trailing bytes");
  }

  out.order = static_cast<std::uint8_t>(order);
  out.vocabSize = vocabSize;
  out.unkLog10 = unkLog10;
  return NgramStatus::Ok;
}

NgramStatus validateNgramContract(const NgramModel& model, const std::string& declaredTokenization,
                                  const std::string& fingerprint, std::string* error) {
  if (model.tokenization != declaredTokenization) {
    return fail(NgramStatus::ContractMismatch, error,
                "tokenization declaration '" + declaredTokenization + "' does not match metadata '" +
                    model.tokenization + "'");
  }
  if (model.fingerprint != fingerprint) {
    return fail(NgramStatus::ContractMismatch, error,
                "fingerprint " + fingerprint + " does not match metadata " + model.fingerprint);
  }
  return NgramStatus::Ok;
}

}
