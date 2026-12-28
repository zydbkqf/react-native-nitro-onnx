#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "AdapterPtr.hpp"
#include "ModelContract.hpp"
#include "RerankScoring.hpp"
#include "TextBatchBuilder.hpp"

#include "nitro_onnx/session/native_session.hpp"

namespace nitro::onnx::text {

// Task 'rerank' (dev/P1-extend.md §5.11): a cross-encoder scores each
// (query, document) pair in one run per chunk, so `maxBatchSize` never leaks to
// the caller as BATCH_TOO_LARGE (§3.12).
class TextRerankerEngine {
 public:
  static std::shared_ptr<TextRerankerEngine> create(
      std::shared_ptr<::nitro_onnx::session::NativeSession> session, AdapterPtr adapter,
      ModelContract contract, ModelConfig config, size_t truncationLimit);

  /**
   * Scores every document, sorts by score descending (ties keep the lower
   * index) and truncates to `topK` (0 = the caller already short-circuited).
   */
  std::vector<RankedDocumentScore> rerank(const std::string& query,
                                          const std::vector<std::string>& documents, size_t topK);

  // Node-level per-EP evidence; finishes profiling first (idempotent).
  std::vector<::nitro_onnx::core::ExecutionEvidence> executionEvidence() const;

 private:
  TextRerankerEngine(std::shared_ptr<::nitro_onnx::session::NativeSession> session,
                     AdapterPtr adapter, ModelContract contract, ModelConfig config,
                     size_t truncationLimit);

  /** One run over at most `maxBatchSize` pairs; `base` restores the caller's indices. */
  void runChunk(const std::string& query, const std::vector<std::string>& documents,
                size_t begin, size_t end, std::vector<RankedDocumentScore>& out);

  /** §3.2: distinguishes "the query alone already overflows" from a bad template. */
  bool queryExceedsBudget(const std::string& query) const;

  std::shared_ptr<::nitro_onnx::session::NativeSession> session_;
  AdapterPtr adapter_;
  ModelContract contract_;
  ModelConfig config_;
  size_t truncationLimit_ = 0;
};

}  // namespace nitro::onnx::text
