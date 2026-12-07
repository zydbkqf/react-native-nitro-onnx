// ------------------------------------------------------------------------------
// SpeakerManager.cpp
// ------------------------------------------------------------------------------
#include "SpeakerManager.hpp"

#include "AudioUtils.hpp"

#include <NitroModules/ArrayBuffer.hpp>

namespace margelo::nitro::onnx::speech {

namespace {

RegisteredSpeaker toRegisteredSpeaker(const SpeakerEngineRegisteredSpeaker& native) {
  return RegisteredSpeaker(native.id, native.name, native.embeddingPath);
}

std::vector<RegisteredSpeaker> toRegisteredSpeakers(const std::vector<SpeakerEngineRegisteredSpeaker>& natives) {
  std::vector<RegisteredSpeaker> result;
  result.reserve(natives.size());
  for (const auto& native : natives) {
    result.push_back(toRegisteredSpeaker(native));
  }
  return result;
}

}  // namespace

SpeakerManager::SpeakerManager()
    : HybridObject(TAG) {}

SpeakerManager::~SpeakerManager() {
  engine_.unload();
}

std::shared_ptr<Promise<void>> SpeakerManager::load(const SpeakerEmbeddingConfig& config) {
  const auto ticket = loadOrder_.next();
  try {
    return Promise<void>::async([self = shared_cast<SpeakerManager>(), config, ticket]() {
      // Call order, not pool order: an unload issued after this load must not run
      // first and resolve while this engine is still being installed.
      auto turn = self->loadOrder_.wait(ticket);

      SpeakerEngineConfig native;
      native.modelDir = config.modelDir;
      native.model = config.model;
      native.numThreads = config.numThreads;
      self->engine_.load(native);
    });
  } catch (...) {
    // The task never reached the pool: the turn has to be ended by hand,
    // or every later ticket waits for a turn that will never finish.
    loadOrder_.skip(ticket);
    throw;
  }
}

bool SpeakerManager::isLoaded() {
  return engine_.isLoaded();
}

std::shared_ptr<Promise<std::shared_ptr<ArrayBuffer>>> SpeakerManager::computeEmbedding(
    const std::shared_ptr<ArrayBuffer>& samples) {
  auto floatSamples = bytesToFloatVector(samples->data(), samples->size());
  return Promise<std::shared_ptr<ArrayBuffer>>::async([self = shared_cast<SpeakerManager>(), floatSamples]() {
    auto embedding = self->engine_.computeEmbedding(floatSamples);
    auto bytes = floatVectorToBytes(embedding);
    return ArrayBuffer::move(std::move(bytes));
  });
}

double SpeakerManager::dim() {
  return static_cast<double>(engine_.embeddingDim());
}

std::shared_ptr<Promise<std::shared_ptr<ArrayBuffer>>> SpeakerManager::getEmbedding(const std::string& id) {
  return Promise<std::shared_ptr<ArrayBuffer>>::async([self = shared_cast<SpeakerManager>(), id]() {
    auto embedding = self->engine_.getEmbedding(id);
    if (embedding.empty()) {
      throw std::invalid_argument("Speaker not found: " + id);
    }
    return ArrayBuffer::move(floatVectorToBytes(embedding));
  });
}

std::shared_ptr<Promise<RegisteredSpeaker>> SpeakerManager::registerSpeaker(
    const std::string& id,
    const std::string& name,
    const std::shared_ptr<ArrayBuffer>& embedding) {
  auto floatEmbedding = bytesToFloatVector(embedding->data(), embedding->size());
  return Promise<RegisteredSpeaker>::async([self = shared_cast<SpeakerManager>(), id, name, floatEmbedding]() {
    return toRegisteredSpeaker(self->engine_.registerSpeaker(id, name, floatEmbedding));
  });
}

std::shared_ptr<Promise<RegisteredSpeaker>> SpeakerManager::registerSpeakerFromFile(
    const std::string& id,
    const std::string& name,
    const std::string& path) {
  return Promise<RegisteredSpeaker>::async([self = shared_cast<SpeakerManager>(), id, name, path]() {
    return toRegisteredSpeaker(self->engine_.registerSpeakerFromFile(id, name, path));
  });
}

std::shared_ptr<Promise<std::vector<RegisteredSpeaker>>> SpeakerManager::listSpeakers() {
  return Promise<std::vector<RegisteredSpeaker>>::async([self = shared_cast<SpeakerManager>()]() {
    return toRegisteredSpeakers(self->engine_.listSpeakers());
  });
}

std::shared_ptr<Promise<void>> SpeakerManager::removeSpeaker(const std::string& id) {
  return Promise<void>::async([self = shared_cast<SpeakerManager>(), id]() {
    self->engine_.removeSpeaker(id);
  });
}

std::shared_ptr<Promise<std::string>> SpeakerManager::search(
    const std::shared_ptr<ArrayBuffer>& embedding, double threshold) {
  auto floatEmbedding = bytesToFloatVector(embedding->data(), embedding->size());
  return Promise<std::string>::async([self = shared_cast<SpeakerManager>(), floatEmbedding, threshold]() {
    return self->engine_.search(floatEmbedding, static_cast<float>(threshold));
  });
}

std::shared_ptr<Promise<bool>> SpeakerManager::verify(
    const std::string& id, const std::shared_ptr<ArrayBuffer>& embedding, double threshold) {
  auto floatEmbedding = bytesToFloatVector(embedding->data(), embedding->size());
  return Promise<bool>::async([self = shared_cast<SpeakerManager>(), id, floatEmbedding, threshold]() {
    return self->engine_.verify(id, floatEmbedding, static_cast<float>(threshold));
  });
}

std::shared_ptr<Promise<std::vector<SpeakerMatch>>> SpeakerManager::getBestMatches(
    const std::shared_ptr<ArrayBuffer>& embedding, double threshold, double n) {
  auto floatEmbedding = bytesToFloatVector(embedding->data(), embedding->size());
  return Promise<std::vector<SpeakerMatch>>::async(
      [self = shared_cast<SpeakerManager>(), floatEmbedding, threshold, n]() {
        auto matches = self->engine_.getBestMatches(
            floatEmbedding, static_cast<float>(threshold), static_cast<int32_t>(n));
        std::vector<SpeakerMatch> result;
        result.reserve(matches.size());
        for (const auto& m : matches) {
          result.emplace_back(m.id, m.name, static_cast<double>(m.score));
        }
        return result;
      });
}

std::shared_ptr<Promise<void>> SpeakerManager::unload() {
  const auto ticket = loadOrder_.next();
  try {
    return Promise<void>::async([self = shared_cast<SpeakerManager>(), ticket]() {
      // An unload waits for the load issued before it; see LoadOrder.
      auto turn = self->loadOrder_.wait(ticket);
      self->engine_.unload();
    });
  } catch (...) {
    // The task never reached the pool: the turn has to be ended by hand,
    // or every later ticket waits for a turn that will never finish.
    loadOrder_.skip(ticket);
    throw;
  }
}

}  // namespace margelo::nitro::onnx::speech
