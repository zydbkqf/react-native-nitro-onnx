#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "AdapterPtr.hpp"
#include "MatchDecision.hpp"
#include "ModelContract.hpp"
#include "PairBudget.hpp"
#include "TextBatchBuilder.hpp"

#include "nitro_onnx/session/native_session.hpp"

namespace nitro::onnx::text {

// Task 'nli' (P2-gaps §8.3, §8.6): every reference is run twice, once as the
// premise and once as the hypothesis. Output is the four probabilities the
// decision layer needs; nothing about labels or thresholds lives here.
//
// Two things this engine owns and the caller must not duplicate:
//  - truncation, because the tokenizer's own strategies are positional and the
//    contract is about roles (§8.6);
//  - the placement of reference / answer in the pair, which `premiseSide`
//    decides and which must stay the same across both directions.
class NliEngine {
 public:
  static std::shared_ptr<NliEngine> create(std::shared_ptr<::nitro_onnx::session::NativeSession> session,
                                           AdapterPtr adapter, ModelContract contract,
                                           ModelConfig config, model::PairTruncationPolicy policy);

  /** One judgement per reference, in the caller's order. */
  std::vector<model::PairJudgement> judge(const std::string& answer,
                                          const std::vector<std::string>& references);

  // Node-level per-EP evidence; finishes profiling first (idempotent).
  std::vector<::nitro_onnx::core::ExecutionEvidence> executionEvidence() const;

 private:
  NliEngine(std::shared_ptr<::nitro_onnx::session::NativeSession> session, AdapterPtr adapter,
            ModelContract contract, ModelConfig config, model::PairTruncationPolicy policy);

  /** Content budget = window minus the pair template, measured once at load. */
  std::size_t contentBudget() const { return contentBudget_; }

  /** Runs 2 × (end - begin) pairs: forward then backward for each reference. */
  void runChunk(const std::string& answer, const std::vector<std::string>& references, std::size_t begin,
                std::size_t end, std::vector<model::PairJudgement>& out);

  /** A side's text together with its full (untruncated) encoding. */
  struct EncodedSide {
    std::string text;
#ifdef NITRO_ONNX_TEXT_HAS_TOKENIZERS
    TokenizedSequence sequence;
#endif
  };

  EncodedSide encodeSide(std::string_view text) const;
  /** Prefix of at most `tokens` tokens, cut on a code point boundary. */
  std::string sliceToTokens(const EncodedSide& side, std::size_t tokens) const;

  std::shared_ptr<::nitro_onnx::session::NativeSession> session_;
  AdapterPtr adapter_;
  ModelContract contract_;
  ModelConfig config_;
  model::PairTruncationPolicy policy_;
  std::size_t contentBudget_ = 0;
};

}  // namespace nitro::onnx::text