// ------------------------------------------------------------------------------
// LanguageId.cpp
// ------------------------------------------------------------------------------
#include "LanguageId.hpp"

#include "AudioUtils.hpp"

namespace margelo::nitro::onnx::speech {

LanguageId::LanguageId() : HybridObject(TAG) {}

LanguageId::~LanguageId() {
  engine_.unload();
}

std::shared_ptr<Promise<void>> LanguageId::load(const LanguageIdConfig& config) {
  const auto ticket = loadOrder_.next();
  try {
    return Promise<void>::async([self = shared_cast<LanguageId>(), config, ticket]() {
      // Call order, not pool order: an unload issued after this load must not run
      // first and resolve while this engine is still being installed.
      auto turn = self->loadOrder_.wait(ticket);

      LanguageIdEngineConfig native;
      native.modelDir = config.modelDir;
      native.whisperEncoder = config.whisperEncoder;
      native.whisperDecoder = config.whisperDecoder;
      native.numThreads = static_cast<int32_t>(config.numThreads.value_or(1));
      native.debug = config.debug.value_or(false);
      native.provider = config.provider.value_or("cpu");
      self->engine_.load(native);
    });
  } catch (...) {
    // The task never reached the pool: the turn has to be ended by hand,
    // or every later ticket waits for a turn that will never finish.
    loadOrder_.skip(ticket);
    throw;
  }
}

bool LanguageId::isLoaded() {
  return engine_.isLoaded();
}

std::shared_ptr<Promise<LanguageIdResult>> LanguageId::identify(
    const std::shared_ptr<ArrayBuffer>& samples) {
  auto floatSamples = bytesToFloatVector(samples->data(), samples->size());
  return Promise<LanguageIdResult>::async([self = shared_cast<LanguageId>(), floatSamples]() {
    return LanguageIdResult(self->engine_.identify(floatSamples));
  });
}

std::shared_ptr<Promise<LanguageIdResult>> LanguageId::identifyFile(const std::string& path) {
  return Promise<LanguageIdResult>::async([self = shared_cast<LanguageId>(), path]() {
    return LanguageIdResult(self->engine_.identifyFile(path));
  });
}

std::shared_ptr<Promise<void>> LanguageId::unload() {
  const auto ticket = loadOrder_.next();
  try {
    return Promise<void>::async([self = shared_cast<LanguageId>(), ticket]() {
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
