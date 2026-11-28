// ------------------------------------------------------------------------------
// NitroOnnxSpeech.cpp
// ------------------------------------------------------------------------------
#include "NitroOnnxSpeech.hpp"

#include "AudioTagging.hpp"
#include "ForcedAligner.hpp"
#include "KeywordSpotter.hpp"
#include "LanguageId.hpp"
#include "OfflineAsr.hpp"
#include "Punctuation.hpp"
#include "ResourceDir.hpp"
#include "SourceSeparation.hpp"
#include "SpeakerDiarization.hpp"
#include "SpeakerManager.hpp"
#include "SpeechEnhancement.hpp"
#include "StreamingAsr.hpp"
#include "StreamingDiarization.hpp"
#include "Tts.hpp"
#include "Vad.hpp"
#include "Version.hpp"

#include <cstdio>
#include <cstring>
#include <thread>

#ifdef __ANDROID__
#include <sys/system_properties.h>
#endif

namespace margelo::nitro::onnx::speech {

NitroOnnxSpeech::NitroOnnxSpeech()
    : HybridObject(TAG) {}

NitroOnnxSpeech::~NitroOnnxSpeech() = default;

std::shared_ptr<HybridVadSpec> NitroOnnxSpeech::createVad() {
  return std::make_shared<Vad>();
}

std::shared_ptr<HybridOfflineAsrSpec> NitroOnnxSpeech::createOfflineAsr() {
  return std::make_shared<OfflineAsr>();
}

std::shared_ptr<HybridStreamingAsrSpec> NitroOnnxSpeech::createStreamingAsr() {
  return std::make_shared<StreamingAsr>();
}

std::shared_ptr<HybridTtsSpec> NitroOnnxSpeech::createTts() {
  return std::make_shared<Tts>();
}

std::shared_ptr<HybridSpeakerManagerSpec> NitroOnnxSpeech::createSpeakerManager() {
  return std::make_shared<SpeakerManager>();
}

std::shared_ptr<HybridSpeakerDiarizationSpec> NitroOnnxSpeech::createSpeakerDiarization() {
  return std::make_shared<SpeakerDiarization>();
}

std::shared_ptr<HybridStreamingDiarizationSpec> NitroOnnxSpeech::createStreamingDiarization() {
  return std::make_shared<StreamingDiarization>();
}

std::shared_ptr<HybridForcedAlignerSpec> NitroOnnxSpeech::createForcedAligner() {
  return std::make_shared<ForcedAligner>();
}

std::shared_ptr<HybridLanguageIdSpec> NitroOnnxSpeech::createLanguageId() {
  return std::make_shared<LanguageId>();
}

std::shared_ptr<HybridSpeechEnhancementSpec> NitroOnnxSpeech::createSpeechEnhancement() {
  return std::make_shared<SpeechEnhancement>();
}

std::shared_ptr<HybridKeywordSpotterSpec> NitroOnnxSpeech::createKeywordSpotter() {
  return std::make_shared<KeywordSpotter>();
}

std::shared_ptr<HybridPunctuationSpec> NitroOnnxSpeech::createPunctuation() {
  return std::make_shared<Punctuation>();
}

std::shared_ptr<HybridAudioTaggingSpec> NitroOnnxSpeech::createAudioTagging() {
  return std::make_shared<AudioTagging>();
}

std::shared_ptr<HybridSourceSeparationSpec> NitroOnnxSpeech::createSourceSeparation() {
  return std::make_shared<SourceSeparation>();
}

std::string NitroOnnxSpeech::getVersion() {
  return NITRO_ONNX_SPEECH_VERSION;
}

double NitroOnnxSpeech::getCpuCoreCount() {
  return static_cast<double>(std::thread::hardware_concurrency());
}

std::string NitroOnnxSpeech::getQualcommSoc() {
#ifdef __ANDROID__
  // 1) Try ro.soc.model first (available on most modern Android devices).
  char prop[PROP_VALUE_MAX] = {0};
  if (__system_property_get("ro.soc.model", prop) > 0 && prop[0] != '\0') {
    return std::string(prop);
  }

  // 2) Fall back to parsing /proc/cpuinfo Hardware line.
  FILE* f = fopen("/proc/cpuinfo", "r");
  if (!f) return "";
  char line[256];
  while (fgets(line, sizeof(line), f)) {
    if (strncmp(line, "Hardware", 8) == 0) {
      char* colon = strchr(line, ':');
      if (!colon) break;
      char* val = colon + 1;
      while (*val == ' ' || *val == '\t') ++val;
      char* nl = strchr(val, '\n');
      if (nl) *nl = '\0';
      if (strstr(val, "Qualcomm") == nullptr) break;
      const char* last = strrchr(val, ' ');
      if (last && *(last + 1) != '\0') {
        fclose(f);
        return std::string(last + 1);
      }
      fclose(f);
      return std::string(val);
    }
  }
  fclose(f);
#endif
  return "";
}

}  // namespace margelo::nitro::onnx::speech
