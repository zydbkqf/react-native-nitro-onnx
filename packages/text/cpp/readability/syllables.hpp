#pragma once

#include <cstddef>
#include <map>
#include <string>
#include <string_view>

namespace nitro::onnx::text {

enum class SyllableDictionaryStatus { Ok, InvalidUtf8, InvalidLine, InvalidCount, DuplicateEntry };

// Optional `syllable-en.bin`: one `word<TAB>count` per line, `#` comments and
// blank lines ignored. The rule counter is the fallback, never disabled.
class SyllableCounter {
 public:
  SyllableDictionaryStatus loadDictionary(std::string_view bytes);

  // Counts syllables of one word token. Pure numbers contribute 0; apostrophe
  // segments are counted separately; dictionary hits win over the rule.
  int count(const std::string& token) const;

 private:
  int countByRule(std::string_view asciiOrMixed) const;
  std::map<std::string, int> dictionary_;
};

}  // namespace nitro::onnx::text
