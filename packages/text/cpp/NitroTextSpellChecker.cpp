#include "NitroTextSpellChecker.hpp"

#include <algorithm>
#include <cmath>
#include <exception>
#include <utility>

#include <NitroModules/Promise.hpp>

#include "LoadState.hpp"
#include "RunAdmission.hpp"
#include "TextErrors.hpp"
#include "assets/bundled_assets.hpp"
#include "base/utf8_offset.hpp"
#include "hunspell/hunspell_adapter.hpp"
#include "model/ScalarConfig.hpp"
#include "platform/ModelBytes.hpp"

namespace margelo::nitro::onnx::text {

namespace {

using ::nitro::onnx::text::HunspellAdapter;
using ::nitro::onnx::text::assets::BundledAssets;
using ::nitro::onnx::text::assets::kBundledSpellEnAffPath;
using ::nitro::onnx::text::assets::kBundledSpellEnDicPath;
using ::nitro::onnx::text::SpellHit;
using ::nitro::onnx::text::TextErrorCode;
using ::nitro::onnx::text::LoadClaim;
using ::nitro::onnx::text::TextException;
using ::nitro::onnx::text::platform::resolveModelPath;

// The API is word-level by contract: a sentence would silently be treated as
// one big unknown word (design §8.7).
bool hasWhitespace(const std::string& text) {
  for (char character : text) {
    if (character == ' ' || character == '\t' || character == '\n' || character == '\r' ||
        character == '\f' || character == '\v') {
      return true;
    }
  }
  return false;
}

}  // namespace

struct RunGuard {
  std::atomic<int>& counter;
  ~RunGuard() { counter.fetch_sub(1); }
};

NitroTextSpellChecker::NitroTextSpellChecker() : HybridObject(TAG) {}
NitroTextSpellChecker::~NitroTextSpellChecker() = default;

void NitroTextSpellChecker::assertLoaded() {
  std::unique_lock lock(mutex_);
  assertLoadedUnderLock();
}

void NitroTextSpellChecker::assertLoadedUnderLock() {
  switch (state_) {
    case State::Loaded: return;
    case State::Loading:
      throw TextException(TextErrorCode::LoadInProgress, "the dictionaries are being loaded");
    case State::Unloading:
      throw TextException(TextErrorCode::UnloadInFlight, "an unload is still in progress");
    case State::Idle:
      throw TextException(TextErrorCode::NotLoaded, "check() needs a loaded dictionary");
  }
}

std::shared_ptr<Promise<void>> NitroTextSpellChecker::load(const SpellCheckerConfig& config) {
  LoadClaim claim(mutex_, state_);

  size_t maxCandidates = 5;
  // Omitted means "the packaged pair"; an explicit empty array is still a
  // config error, since it is what a filter that selected nothing looks like.
  if (config.dictionaries.has_value() && config.dictionaries->empty()) {
    throw TextException(TextErrorCode::ConfigInvalid,
                        "dictionaries was passed but is empty; omit it to use the packaged en_US pair");
  }
  if (config.maxCandidates.has_value()) {
    maxCandidates = ::nitro::onnx::text::requireCount(
        config.maxCandidates.value(), "maxCandidates", true, TextErrorCode::ConfigInvalid);
  }

  // Resolve before the async hop: path resolution is cheap, and a bad base is a
  // config error the caller should see immediately.
  std::vector<std::pair<std::string, std::string>> paths;
  if (!config.dictionaries.has_value()) {
    // Bundled route: resolving through BundledAssets is what makes the pair a
    // verified unit for capabilities(), and it throws ConfigInvalid (not
    // AssetNotFound) when this build ships nothing, which is the honest message
    // for "pass dictionaries yourself".
    paths.emplace_back(BundledAssets::resolve(std::string(kBundledSpellEnAffPath)),
                       BundledAssets::resolve(std::string(kBundledSpellEnDicPath)));
  } else {
    paths.reserve(config.dictionaries->size());
    for (const HunspellDictionary& dictionary : config.dictionaries.value()) {
      // dic and aff are an explicit pair; no filename inference (design §6.3).
      paths.emplace_back(resolveModelPath(dictionary.aff, "aff"), resolveModelPath(dictionary.dic, "dic"));
    }
  }
  auto task = Promise<void>::async([self = std::dynamic_pointer_cast<NitroTextSpellChecker>(shared_from_this()),
                                   paths = std::move(paths), maxCandidates]() mutable {
    std::vector<std::unique_ptr<HunspellAdapter>> dictionaries;
    try {
      dictionaries.reserve(paths.size());
      for (const auto& [affPath, dicPath] : paths) {
        dictionaries.push_back(HunspellAdapter::create(affPath, dicPath));
      }
    } catch (...) {
      std::unique_lock lock(self->mutex_);
      self->state_ = State::Idle;
      throw;
    }

    std::unique_lock lock(self->mutex_);
    self->dictionaries_ = std::move(dictionaries);
    self->maxCandidates_ = maxCandidates;
    self->state_ = State::Loaded;
  });
  claim.release();
  return task;
}

bool NitroTextSpellChecker::isLoaded() {
  std::unique_lock lock(mutex_);
  return state_ == State::Loaded;
}

std::shared_ptr<Promise<std::vector<SpellCandidate>>> NitroTextSpellChecker::check(
    const std::string& text, const std::optional<CheckOptions>& options) {
  size_t limit = 0;
  {
    std::unique_lock lock(mutex_);
    assertLoadedUnderLock();
    limit = maxCandidates_;
    if (options.has_value() && options->maxCandidates.has_value()) {
      limit = ::nitro::onnx::text::requireCount(
          options->maxCandidates.value(), "maxCandidates", true, TextErrorCode::ConfigInvalid);
    }
  }

  ::nitro::onnx::text::admitRun(mutex_, state_, inFlight_);
  ::nitro::onnx::text::SyncRunGuard sync{inFlight_};

  return ::nitro::onnx::text::spawnAdmitted<Promise<std::vector<SpellCandidate>>>(
      sync, [self = std::dynamic_pointer_cast<NitroTextSpellChecker>(shared_from_this()), text, limit]() mutable {
        RunGuard guard{self->inFlight_};
        if (::nitro::onnx::text::validateUtf8(text) != ::nitro::onnx::text::OffsetMapStatus::Ok) {
          throw TextException(TextErrorCode::InvalidUnicodeInput, "text is not well-formed UTF-8");
        }
        // Empty or multi-word input is a shape error, not an empty result: the
        // caller must tokenise first (design §8.7, §8.10.1).
        if (text.empty() || hasWhitespace(text)) {
          throw TextException(TextErrorCode::InvalidInput, "check() takes exactly one word");
        }

        std::unique_lock lock(self->mutex_);
        self->assertLoadedUnderLock();

        std::vector<SpellCandidate> results;
        std::vector<SpellHit> merged;
        for (const auto& dictionary : self->dictionaries_) {
          if (dictionary->check(text)) {
            // First accepting dictionary ends the query; a correct word yields
            // no candidates at all.
            return results;
          }
          for (const auto& hit : dictionary->suggest(text, limit)) {
            merged.push_back(hit);
          }
        }

        // Two dictionaries may suggest the same word with different distances;
        // keep the better hit, then rank exactly once (§8.11).
        std::sort(merged.begin(), merged.end(), [](const SpellHit& left, const SpellHit& right) {
          if (left.word != right.word) {
            return left.word < right.word;
          }
          return left.distance < right.distance;
        });
        merged.erase(std::unique(merged.begin(), merged.end(),
                                 [](const SpellHit& left, const SpellHit& right) { return left.word == right.word; }),
                     merged.end());
        std::sort(merged.begin(), merged.end(), [](const SpellHit& left, const SpellHit& right) {
          if (left.score != right.score) {
            return left.score > right.score;
          }
          if (left.distance != right.distance) {
            return left.distance < right.distance;
          }
          return left.word < right.word;
        });

        results.reserve(std::min(merged.size(), limit));
        for (size_t index = 0; index < merged.size() && index < limit; index++) {
          SpellCandidate candidate;
          candidate.word = merged[index].word;
          candidate.distance = merged[index].distance;
          candidate.score = merged[index].score;
          results.push_back(std::move(candidate));
        }
        return results;
      });
}

std::shared_ptr<Promise<void>> NitroTextSpellChecker::unload() {
  ::nitro::onnx::text::UnloadClaim claim(mutex_, state_, inFlight_);
  if (claim.empty()) return Promise<void>::resolved();

  auto task = Promise<void>::async([self = std::dynamic_pointer_cast<NitroTextSpellChecker>(shared_from_this())]() mutable {
    {
      std::unique_lock lock(self->mutex_);
      self->dictionaries_.clear();
    }
    ::nitro::onnx::text::finishUnload(self->mutex_, self->state_);
  });
  claim.release();
  return task;
}

}  // namespace margelo::nitro::onnx::text
