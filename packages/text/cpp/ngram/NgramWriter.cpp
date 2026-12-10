#include "NgramReader.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <sstream>

#include "base/utf8_offset.hpp"

namespace nitro::onnx::text {
namespace {

constexpr std::uint32_t kUnigramSize = 16;
constexpr std::uint32_t kBigramSize = 20;
constexpr std::uint32_t kTrigramSize = 24;

NgramStatus fail(std::string* error, const std::string& detail) {
  if (error) *error = detail;
  return NgramStatus::ModelLoadFailed;
}

void appendU32(std::string& out, std::uint32_t value) { out.append(reinterpret_cast<const char*>(&value), 4); }
void appendU64(std::string& out, std::uint64_t value) { out.append(reinterpret_cast<const char*>(&value), 8); }
void appendF32(std::string& out, float value) { out.append(reinterpret_cast<const char*>(&value), 4); }
void appendU16(std::string& out, std::uint16_t value) { out.append(reinterpret_cast<const char*>(&value), 2); }

void appendGram(std::string& out, std::uint32_t id, float log10, float bow, bool hasBow) {
  appendU32(out, id);
  appendF32(out, log10);
  appendF32(out, bow);
  appendU32(out, hasBow ? 1u : 0u);
}

void padTo8(std::string& out) {
  while (out.size() % 8 != 0) out.push_back('\0');
}

std::uint64_t hashToU64(const std::string& hex) {
  std::uint64_t value = 0;
  for (char c : hex) value = (value << 4) | static_cast<std::uint64_t>(c <= '9' ? c - '0' : c - 'a' + 10);
  return value;
}

bool validFingerprint(const std::string& value) {
  if (value.size() != 16) return false;
  for (char c : value) {
    if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
  }
  return true;
}

struct Layout {
  std::uint32_t offset = 0;
  std::uint32_t length = 0;
  std::uint32_t count = 0;
};

}  // namespace

NgramStatus writeNgram1(const NgramModel& model, std::string& out, std::string* error) {
  out.clear();
  if (model.order < 1 || model.order > 3) return fail(error, "order must be 1..3");
  if (model.vocab.size() != model.vocabSize || model.vocabSize == 0) {
    return fail(error, "vocabSize disagrees with vocab");
  }
  if (model.unigrams.size() != model.vocabSize) return fail(error, "unigrams must cover every id");
  if (model.unkId >= model.vocabSize) return fail(error, "unkId out of range");
  if (!std::isfinite(model.unkLog10)) return fail(error, "unkLog10 is not finite");
  if (model.vocab[model.unkId] != "<unk>") return fail(error, "<unk> must sit at unkId");
  if (model.tokenization != "word:en" && model.tokenization != "word:zh" &&
      model.tokenization != "char" && model.tokenization != "jieba-word") {
    return fail(error, "unknown metadata tokenization");
  }
  if (!validFingerprint(model.fingerprint) || model.fingerprintAlgo != ngramFingerprintAlgo()) {
    return fail(error, "fingerprint/fingerprintAlgo not canonical");
  }
  if (std::fabs(model.unigrams[model.unkId].log10 - model.unkLog10) > 1e-6f) {
    return fail(error, "unkLog10 disagrees with the <unk> unigram");
  }
  for (std::uint32_t i = 0; i < model.vocabSize; ++i) {
    const NgramUnigram& gram = model.unigrams[i];
    if (gram.id != i) return fail(error, "unigram ids must be dense and ordered");
    if (!std::isfinite(gram.log10) || !std::isfinite(gram.bow)) return fail(error, "non-finite unigram");
    if (model.order == 1 && gram.hasBow) return fail(error, "highest-order unigrams must not carry bow");
  }

  std::string metadata;
  auto put = [&](const char* key, const std::string& value) {
    if (value.size() > 0xffff) return false;
    appendU16(metadata, static_cast<std::uint16_t>(std::strlen(key)));
    metadata.append(key);
    appendU16(metadata, static_cast<std::uint16_t>(value.size()));
    metadata.append(value);
    return true;
  };
  if (!put("tokenization", model.tokenization) || !put("fingerprint", model.fingerprint) ||
      !put("fingerprintAlgo", model.fingerprintAlgo)) {
    return fail(error, "metadata value too long");
  }
  {
    std::ostringstream id;
    id << model.unkId;
    put("unkId", id.str());
  }

  std::string vocab;
  for (std::uint32_t i = 0; i < model.vocabSize; ++i) {
    const std::string& token = model.vocab[i];
    if (token.empty()) return fail(error, "empty vocab token");
    appendU32(vocab, i);
    appendU32(vocab, static_cast<std::uint32_t>(token.size()));
    vocab.append(token);
  }

  std::string unigrams;
  for (const NgramUnigram& gram : model.unigrams) {
    appendGram(unigrams, gram.id, gram.log10, gram.bow, gram.hasBow);
  }

  std::string bigrams;
  std::vector<NgramBigram> sortedBigrams = model.bigrams;
  std::sort(sortedBigrams.begin(), sortedBigrams.end(),
            [](const NgramBigram& a, const NgramBigram& b) {
              return a.ctx0 != b.ctx0 ? a.ctx0 < b.ctx0 : a.id < b.id;
            });
  for (size_t i = 0; i < sortedBigrams.size(); ++i) {
    const NgramBigram& gram = sortedBigrams[i];
    if (gram.ctx0 >= model.vocabSize || gram.id >= model.vocabSize) {
      return fail(error, "bigram id out of range");
    }
    if (i > 0 && sortedBigrams[i - 1].ctx0 == gram.ctx0 && sortedBigrams[i - 1].id == gram.id) {
      return fail(error, "duplicate bigram key");
    }
    if (model.order < 2) return fail(error, "bigrams without order 2");
    if (model.order == 2 && gram.hasBow) return fail(error, "highest-order bigrams must not carry bow");
    if (!std::isfinite(gram.log10) || !std::isfinite(gram.bow)) return fail(error, "non-finite bigram");
    appendU32(bigrams, gram.ctx0);
    appendGram(bigrams, gram.id, gram.log10, gram.bow, gram.hasBow);
  }

  std::string trigrams;
  std::vector<NgramTrigram> sortedTrigrams = model.trigrams;
  std::sort(sortedTrigrams.begin(), sortedTrigrams.end(),
            [](const NgramTrigram& a, const NgramTrigram& b) {
              if (a.ctx0 != b.ctx0) return a.ctx0 < b.ctx0;
              if (a.ctx1 != b.ctx1) return a.ctx1 < b.ctx1;
              return a.id < b.id;
            });
  for (size_t i = 0; i < sortedTrigrams.size(); ++i) {
    const NgramTrigram& gram = sortedTrigrams[i];
    if (gram.ctx0 >= model.vocabSize || gram.ctx1 >= model.vocabSize || gram.id >= model.vocabSize) {
      return fail(error, "trigram id out of range");
    }
    if (i > 0 && sortedTrigrams[i - 1].ctx0 == gram.ctx0 && sortedTrigrams[i - 1].ctx1 == gram.ctx1 &&
        sortedTrigrams[i - 1].id == gram.id) {
      return fail(error, "duplicate trigram key");
    }
    if (model.order < 3) return fail(error, "trigrams without order 3");
    if (gram.hasBow) return fail(error, "highest-order trigrams must not carry bow");
    if (!std::isfinite(gram.log10) || !std::isfinite(gram.bow)) return fail(error, "non-finite trigram");
    appendU32(trigrams, gram.ctx0);
    appendU32(trigrams, gram.ctx1);
    appendGram(trigrams, gram.id, gram.log10, gram.bow, gram.hasBow);
  }

  struct Section {
    std::uint32_t kind;
    const std::string* payload;
    std::uint32_t count;
  };
  std::vector<Section> sections{{1, &metadata, 4}, {2, &vocab, model.vocabSize}, {3, &unigrams, model.vocabSize}};
  if (model.order >= 2) sections.push_back({4, &bigrams, static_cast<std::uint32_t>(sortedBigrams.size())});
  if (model.order >= 3) sections.push_back({5, &trigrams, static_cast<std::uint32_t>(sortedTrigrams.size())});

  const std::uint32_t directoryOffset = 48;
  const std::uint32_t directorySize = static_cast<std::uint32_t>(sections.size() * 16);
  std::vector<Layout> layouts(sections.size());
  std::string body;
  size_t cursor = directoryOffset + directorySize;
  for (size_t i = 0; i < sections.size(); ++i) {
    while (cursor % 8 != 0) {
      body.push_back('\0');
      ++cursor;
    }
    layouts[i].offset = static_cast<std::uint32_t>(cursor);
    layouts[i].length = static_cast<std::uint32_t>(sections[i].payload->size());
    layouts[i].count = sections[i].count;
    body.append(*sections[i].payload);
    cursor += sections[i].payload->size();
  }
  while (cursor % 8 != 0) {
    body.push_back('\0');
    ++cursor;
  }
  const std::uint32_t fileSize = static_cast<std::uint32_t>(cursor);

  out.reserve(fileSize);
  appendU32(out, 0x314d474eu);
  appendU16(out, 1);
  appendU16(out, 48);
  out.push_back('\0');
  out.push_back(static_cast<char>(model.order));
  appendU16(out, model.order == 3 ? 1u : 0u);
  appendU32(out, model.vocabSize);
  appendU64(out, hashToU64(ngramFnv1a64Hex(vocab)));
  appendF32(out, model.unkLog10);
  appendU32(out, static_cast<std::uint32_t>(sections.size()));
  appendU32(out, directoryOffset);
  appendU32(out, fileSize);
  appendU32(out, 0);
  appendU32(out, 0);

  for (size_t i = 0; i < sections.size(); ++i) {
    out.push_back(static_cast<char>(sections[i].kind));
    out.append(3, '\0');
    appendU32(out, layouts[i].offset);
    appendU32(out, layouts[i].length);
    appendU32(out, layouts[i].count);
  }
  out.append(body);
  return NgramStatus::Ok;
}

}
