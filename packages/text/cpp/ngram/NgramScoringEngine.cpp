#include "NgramScoringEngine.hpp"

#include <algorithm>
#include <tuple>

#include "NgramReader.hpp"
#include "NgramTokenizer.hpp"

namespace nitro::onnx::text {

NgramStatus NgramScoringEngine::create(std::string_view bytes, const NgramTokenizer& tokenizer,
                                       std::unique_ptr<NgramScoringEngine>& out, std::string* error) {
  auto engine = std::make_unique<NgramScoringEngine>();
  NgramStatus status = parseNgram1(bytes, engine->model_, error);
  if (status != NgramStatus::Ok) return status;
  status = validateNgramContract(engine->model_, tokenizer.declared(), tokenizer.fingerprint(), error);
  if (status != NgramStatus::Ok) return status;
  engine->ids_.reserve(engine->model_.vocab.size());
  for (std::uint32_t i = 0; i < engine->model_.vocabSize; ++i) {
    engine->ids_.emplace(engine->model_.vocab[i], i);
  }
  out = std::move(engine);
  return NgramStatus::Ok;
}

std::uint32_t NgramScoringEngine::idOf(const std::string& token) const {
  const auto it = ids_.find(token);
  return it == ids_.end() ? model_.unkId : it->second;
}

float NgramScoringEngine::unigramLog10(std::uint32_t id) const {
  return model_.unigrams[id].log10;
}

bool NgramScoringEngine::unigramBow(std::uint32_t id, float& bow) const {
  const NgramUnigram& gram = model_.unigrams[id];
  if (!gram.hasBow) return false;
  bow = gram.bow;
  return true;
}

bool NgramScoringEngine::bigram(std::uint32_t ctx0, std::uint32_t id, float& log10, float& bow,
                                bool& hasBow) const {
  const auto begin = model_.bigrams.begin();
  const auto end = model_.bigrams.end();
  const auto it = std::lower_bound(begin, end, std::pair<std::uint32_t, std::uint32_t>{ctx0, id},
                                   [](const NgramBigram& gram, const std::pair<std::uint32_t, std::uint32_t>& key) {
                                     return gram.ctx0 != key.first ? gram.ctx0 < key.first : gram.id < key.second;
                                   });
  if (it == end || it->ctx0 != ctx0 || it->id != id) return false;
  log10 = it->log10;
  bow = it->bow;
  hasBow = it->hasBow;
  return true;
}

bool NgramScoringEngine::trigram(std::uint32_t ctx0, std::uint32_t ctx1, std::uint32_t id,
                                 float& log10) const {
  const auto begin = model_.trigrams.begin();
  const auto end = model_.trigrams.end();
  const auto it = std::lower_bound(
      begin, end, std::tuple<std::uint32_t, std::uint32_t, std::uint32_t>{ctx0, ctx1, id},
      [](const NgramTrigram& gram, const std::tuple<std::uint32_t, std::uint32_t, std::uint32_t>& key) {
        if (gram.ctx0 != std::get<0>(key)) return gram.ctx0 < std::get<0>(key);
        if (gram.ctx1 != std::get<1>(key)) return gram.ctx1 < std::get<1>(key);
        return gram.id < std::get<2>(key);
      });
  if (it == end || it->ctx0 != ctx0 || it->ctx1 != ctx1 || it->id != id) return false;
  log10 = it->log10;
  return true;
}

float NgramScoringEngine::score(const std::vector<std::string>& history, const std::string& next) const {
  const std::uint32_t word = idOf(next);

  std::vector<std::uint32_t> context;
  const size_t window = static_cast<size_t>(model_.order - 1);
  const size_t start = history.size() > window ? history.size() - window : 0;
  context.reserve(history.size() - start);
  for (size_t i = start; i < history.size(); ++i) context.push_back(idOf(history[i]));

  float accumulated = 0.0f;
  while (!context.empty()) {
    if (context.size() == 2) {
      float log10 = 0.0f;
      if (trigram(context[0], context[1], word, log10)) return accumulated + log10;
      float bow = 0.0f;
      bool hasBow = false;
      float ignored = 0.0f;
      if (bigram(context[0], context[1], ignored, bow, hasBow)) accumulated += bow;
    } else {
      float log10 = 0.0f, bow = 0.0f;
      bool hasBow = false;
      if (bigram(context[0], word, log10, bow, hasBow)) return accumulated + log10;
      if (unigramBow(context[0], bow)) accumulated += bow;
    }
    context.erase(context.begin());
  }
  return accumulated + unigramLog10(word);
}

float NgramScoringEngine::scoreSequence(const std::vector<std::string>& history,
                                        const std::vector<std::string>& tokens) const {
  std::vector<std::string> context = history;
  std::vector<std::uint32_t> contextIds;
  const size_t window = static_cast<size_t>(model_.order - 1);
  const size_t start = context.size() > window ? context.size() - window : 0;
  contextIds.reserve(context.size() - start);
  for (size_t i = start; i < context.size(); ++i) contextIds.push_back(idOf(context[i]));

  float total = 0.0f;
  for (const std::string& token : tokens) {
    const std::uint32_t word = idOf(token);
    std::vector<std::uint32_t> suffix = contextIds;
    float accumulated = 0.0f;
    bool resolved = false;
    while (!suffix.empty()) {
      if (suffix.size() == 2) {
        float log10 = 0.0f;
        if (trigram(suffix[0], suffix[1], word, log10)) {
          accumulated += log10;
          resolved = true;
          break;
        }
        float bow = 0.0f;
        bool hasBow = false;
        float ignored = 0.0f;
        if (bigram(suffix[0], suffix[1], ignored, bow, hasBow)) accumulated += bow;
      } else {
        float log10 = 0.0f, bow = 0.0f;
        bool hasBow = false;
        if (bigram(suffix[0], word, log10, bow, hasBow)) {
          accumulated += log10;
          resolved = true;
          break;
        }
        if (unigramBow(suffix[0], bow)) accumulated += bow;
      }
      suffix.erase(suffix.begin());
    }
    if (!resolved) accumulated += unigramLog10(word);
    total += accumulated;

    if (window == 0) continue;
    contextIds.push_back(word);
    if (contextIds.size() > window) contextIds.erase(contextIds.begin());
  }
  return total;
}

std::vector<float> NgramScoringEngine::scoreMany(const std::vector<std::vector<std::string>>& histories,
                                                 const std::vector<std::string>& next) const {
  std::vector<float> scores;
  scores.reserve(next.size());
  for (size_t i = 0; i < next.size(); ++i) {
    scores.push_back(score(i < histories.size() ? histories[i] : std::vector<std::string>{}, next[i]));
  }
  return scores;
}

}
