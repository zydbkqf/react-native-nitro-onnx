#include "base/lemma_key.hpp"

#include <cstdlib>
#include <stdexcept>

#include "base/sha256.hpp"
#include "utf8proc.h"

namespace nitro::onnx::text {
namespace {

/** Appends `utf8` lowercased code point by code point (simple mapping only). */
LemmaKeyStatus appendSimpleLowercase(std::string_view utf8, std::string& out) {
  const auto* bytes = reinterpret_cast<const utf8proc_uint8_t*>(utf8.data());
  const auto total = static_cast<utf8proc_ssize_t>(utf8.size());
  utf8proc_ssize_t pos = 0;
  while (pos < total) {
    utf8proc_int32_t codePoint = 0;
    const utf8proc_ssize_t step = utf8proc_iterate(bytes + pos, total - pos, &codePoint);
    if (step < 0) return LemmaKeyStatus::InvalidUtf8;
    // utf8proc_tolower is the UnicodeData lowercase field: one code point in, one
    // out. Full lowercase (which would expand İ to i + U+0307) is not available
    // here on purpose.
    utf8proc_uint8_t encoded[4];
    const utf8proc_ssize_t written = utf8proc_encode_char(utf8proc_tolower(codePoint), encoded);
    if (written <= 0) return LemmaKeyStatus::InvalidUtf8;
    out.append(reinterpret_cast<const char*>(encoded), static_cast<std::size_t>(written));
    pos += step;
  }
  return LemmaKeyStatus::Ok;
}

bool isAscii(std::string_view text) {
  for (const char raw : text) {
    if (static_cast<unsigned char>(raw) > 0x7f) return false;
  }
  return true;
}

}  // namespace

LemmaKeyStatus normalizeLemmaKey(std::string_view input, std::string& out) {
  out.clear();
  if (input.empty()) return LemmaKeyStatus::Ok;

  // ASCII is already NFC and its simple lowercase mapping never leaves ASCII, so
  // the table path cannot change the answer; this skips utf8proc_map's
  // allocation entirely, which is most of the cost for English text.
  //
  // The shortcut is pinned, not assumed: `lemma_key_test` compares it against the
  // full utf8proc path for every ASCII byte and for mixed strings, so a
  // divergence breaks the test instead of shipping a second, quieter definition
  // of the key.
  if (isAscii(input)) {
    out.resize(input.size());
    for (std::size_t index = 0; index < input.size(); ++index) {
      const char character = input[index];
      out[index] = (character >= 'A' && character <= 'Z')
                       ? static_cast<char>(character - 'A' + 'a')
                       : character;
    }
    return LemmaKeyStatus::Ok;
  }

  // UTF8PROC_STABLE | UTF8PROC_COMPOSE is what utf8proc_NFC applies; calling
  // `map` with an explicit length avoids depending on a NUL terminator the
  // caller's string_view never promised.
  utf8proc_uint8_t* composed = nullptr;
  const utf8proc_ssize_t length = utf8proc_map(
      reinterpret_cast<const utf8proc_uint8_t*>(input.data()),
      static_cast<utf8proc_ssize_t>(input.size()),
      &composed,
      static_cast<utf8proc_option_t>(UTF8PROC_STABLE | UTF8PROC_COMPOSE));

  if (length == UTF8PROC_ERROR_INVALIDUTF8) {
    return LemmaKeyStatus::InvalidUtf8;
  }
  if (length < 0) {
    // NOMEM / OVERFLOW / NOTIMPLEMENTED: not a property of the input, so not
    // something the caller can act on by passing different bytes.
    throw std::runtime_error("normalizeLemmaKey: utf8proc_map failed");
  }

  const std::string_view nfc(reinterpret_cast<const char*>(composed), static_cast<std::size_t>(length));
  const LemmaKeyStatus status = appendSimpleLowercase(nfc, out);
  std::free(composed);
  if (status != LemmaKeyStatus::Ok) out.clear();
  return status;
}

std::string deriveIndexRevision(std::string_view normalizationOrder, std::string_view unicodeVersion,
                                std::string_view lowercaseMappingDigest, std::string_view dataDigest) {
  std::string joined;
  joined.reserve(normalizationOrder.size() + unicodeVersion.size() +
                 lowercaseMappingDigest.size() + dataDigest.size() + 3);
  joined.append(normalizationOrder);
  joined.push_back('\n');
  joined.append(unicodeVersion);
  joined.push_back('\n');
  joined.append(lowercaseMappingDigest);
  joined.push_back('\n');
  joined.append(dataDigest);
  // 16 characters is enough to tell two builds apart and short enough to print in
  // a log line next to the analyses it explains.
  return sha256Hex(joined).substr(0, 16);
}

std::string combineIndexDigests(std::string_view tableDigest, std::string_view lexiconDigest) {
  // Full digests, not revisions: the revision is what callers print, and folding
  // two 16-character prefixes would make collisions (and the log) smaller than the
  // question deserves.
  std::string joined;
  joined.reserve(tableDigest.size() + lexiconDigest.size() + 1);
  joined.append(tableDigest);
  joined.push_back('\n');
  joined.append(lexiconDigest);
  return sha256Hex(joined);
}

}  // namespace nitro::onnx::text
