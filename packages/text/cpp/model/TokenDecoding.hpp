#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "ModelContract.hpp"

namespace nitro::onnx::text {

// One word-level prediction, the shared input of both decoders. `start` / `end`
// are UTF-16 code units against the original input (§4.6), `text` is exactly
// `input.slice(start, end)`.
struct WordPrediction {
  std::string text;
  std::int32_t start = 0;
  std::int32_t end = 0;
  /** Index into `id2label`, filled by the engine. */
  std::int32_t labelId = 0;
  /** The decoded string for `labelId`; the engine leaves it empty. */
  std::string label;
  float score = 0;
};

// A decoded NER entity (§8.4). `score` is the mean of the word probabilities it
// covers; every word of the span carries the same entity type.
struct DecodedEntity {
  std::string label;
  std::string text;
  std::int32_t start = 0;
  std::int32_t end = 0;
  float score = 0;
};

/**
 * Turns word-level labels into entities (§8.11). Illegal transitions such as
 * `O → I-X` open a new entity instead of being dropped, and an `E-X` that does
 * not match the open entity is emitted on its own.
 */
std::vector<DecodedEntity> decodeEntities(const std::vector<WordPrediction>& words, const std::string& input,
                                          NerLabelScheme scheme);

}  // namespace nitro::onnx::text
