#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "Seq2SeqDecode.hpp"
#include "SessionFactory.hpp"

namespace nitro::onnx::text {

// What the caller is allowed to ask for. Every field has no default on purpose:
// `decoderStart`, `eos` and `pad` come from the catalog, and a default of 0
// would silently mean "mT5" for every other model.
struct Seq2SeqLimits {
  Seq2SeqIds ids;
  /** Declared vocabulary of the artifact; checked against the graph's output. */
  std::size_t vocabSize = 0;
  /** Encoder input cap in tokens; 0 means the graph's own limit. */
  std::size_t maxSourceTokens = 0;
  std::size_t maxNewTokens = 1;
  /** Peak bytes this run may allocate; 0 disables the check. */
  std::size_t memoryBudgetBytes = 0;
};

struct Seq2SeqRequest {
  std::vector<std::int32_t> sourceIds;
  /** Polled before the encoder and before every decoder step. */
  std::function<bool()> cancelled;
};

struct Seq2SeqResult {
  std::vector<std::int32_t> ids;
  Seq2SeqFinish finish = Seq2SeqFinish::MaxNewTokens;
};

// Two graphs, one loop. Kept as one object because the encoder output is the
// only thing that makes the decoder meaningful: exposing them separately would
// let a caller feed the wrong hidden states and get plausible garbage.
class Seq2SeqEngine {
 public:
  Seq2SeqEngine(LoadedModelSession encoder, LoadedModelSession decoder, Seq2SeqLimits limits);
  Seq2SeqEngine(const Seq2SeqEngine&) = delete;
  Seq2SeqEngine& operator=(const Seq2SeqEngine&) = delete;
  ~Seq2SeqEngine();

  /**
   * Throws REQUEST_CANCELLED and MEMORY_LIMIT_EXCEEDED without returning ids:
   * a caller that receives "half a sentence" would read it as "the model had
   * nothing to change", which is the one wrong conclusion to permit.
   */
  Seq2SeqResult run(const Seq2SeqRequest& request) const;

  // Concatenated encoder + decoder per-EP evidence; finishes profiling first.
  std::vector<::nitro_onnx::core::ExecutionEvidence> executionEvidence() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace nitro::onnx::text