#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include "dependency/DependencyTypes.hpp"
#include "tokenizer/tokenizer_adapter.hpp"

#include "nitro_onnx/session/native_session.hpp"

namespace nitro::onnx::text {

struct DependencyParserOptions {
  /** Word cap per sentence; a longer sentence fails with INPUT_TOO_LONG (§5.4). */
  size_t maxTokens = 512;
  /** Sentences per run; §3.12 keeps `BATCH_TOO_LARGE` out of this API. */
  size_t maxBatchSize = 8;
  /** BCP-47 tag handed to the sentence splitter for abbreviation selection. */
  std::string language = "en";
};

/**
 * Biaffine word-level parser behind `DependencyParser.parse()` (§5.4).
 *
 * The model takes one subword grid per word (`subwords [B, W, 20]`, position 0
 * is the ROOT slot) and returns arc / relation / UPOS scores; word segmentation
 * and offsets come from the base layer, never from the model's tokenizer.
 */
class DependencyParserEngine {
 public:
  static std::shared_ptr<DependencyParserEngine> create(
      std::shared_ptr<::nitro_onnx::session::NativeSession> session,
      std::unique_ptr<TokenizerAdapter> tokenizer, DependencyLabelSet labels,
      DependencyParserOptions options);

  /** One entry per input; sentences with no dependency node produce no tree. */
  std::vector<std::vector<DependencyTree>> parse(const std::vector<std::string>& texts) const;

  // Node-level per-EP evidence; finishes profiling first (idempotent).
  std::vector<::nitro_onnx::core::ExecutionEvidence> executionEvidence() const;

 private:
  DependencyParserEngine(std::shared_ptr<::nitro_onnx::session::NativeSession> session,
                         std::unique_ptr<TokenizerAdapter> tokenizer, DependencyLabelSet labels,
                         DependencyParserOptions options);

  struct FlatSentence {
    size_t text = 0;
    DependencySentence sentence;
  };

  void runBatch(const std::vector<FlatSentence>& batch,
                std::vector<std::vector<DependencyTree>>& out) const;

  std::shared_ptr<::nitro_onnx::session::NativeSession> session_;
  std::unique_ptr<TokenizerAdapter> tokenizer_;
  DependencyLabelSet labels_;
  DependencyParserOptions options_;
  size_t relClasses_ = 0;
  size_t uposClasses_ = 0;  // 0 when the graph has no s_pos output
  // Whether the graph wrote the class count in. A symbolic last dimension cannot
  // be compared against `vocabs.json` at load, so the comparison moves to the
  // first run - and the diagnosis changes with it: a mismatch there is the label
  // file's fault, not the model's.
  bool relDeclared_ = false;
  bool uposDeclared_ = false;
};

}
