#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "base/sentence_break.hpp"

namespace nitro::onnx::text {

struct GrammarRuleSuggestion {
  std::string ruleId;
  int32_t start = -1;
  int32_t end = -1;
  std::string message;
};

// §5.8 v1 rule set. Everything is deterministic and report-only: no rewriting,
// no model, spans in UTF-16 against the whole input and clipped to the sentence
// they belong to.
std::vector<GrammarRuleSuggestion> applyGrammarRules(std::string_view utf8,
                                                    const std::vector<SentenceSpan>& sentences);

}
