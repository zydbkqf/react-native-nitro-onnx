#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

// P1.4 (§5.4) shared vocabulary. The public parse() API stays provisional until
// the Spike gate passes, so these types are internal only and never cross the
// Nitro boundary yet.

namespace nitro::onnx::text {

/** One dependency node before decoding; offsets are UTF-16 against the input. */
struct DependencyTokenSpan {
  std::string text;
  int32_t start = -1;
  int32_t end = -1;
};

/** A sentence slice plus the word tokens that may become dependency nodes. */
struct DependencySentence {
  int32_t start = -1;
  int32_t end = -1;
  std::vector<DependencyTokenSpan> tokens;
};

enum class DependencyAlignStatus { Ok, InvalidUtf8, OffsetOverflow, InvalidSpan };

struct DependencyAlignResult {
  DependencyAlignStatus status = DependencyAlignStatus::Ok;
  size_t errorByte = 0;
  std::vector<DependencySentence> sentences;
};

struct DependencyToken {
  /** 1-based index inside the sentence. */
  int32_t index = 0;
  std::string text;
  int32_t start = 0;
  int32_t end = 0;
  /** 0 = ROOT; otherwise a 1-based index inside the same sentence. */
  int32_t head = 0;
  std::string deprel;
  /** Null when the model has no UPOS head; never an empty string. */
  std::optional<std::string> upos;
};

struct DependencyTree {
  int32_t start = -1;
  int32_t end = -1;
  std::vector<DependencyToken> tokens;
};

/** `id -> label` tables, read from the model's label resources. */
struct DependencyLabelSet {
  std::vector<std::string> deprel;
  std::vector<std::string> upos;
};

enum class DependencyDecodeStatus {
  Ok,
  EmptySentence,
  TokenLimitExceeded,
  /** Score vectors do not match `n` tokens. */
  ShapeMismatch,
  /** A label id has no entry in `DependencyLabelSet`. */
  LabelOutOfRange,
  /** Every allowed head scored NaN or -inf. */
  NoValidHead,
};

struct DependencyDecodeResult {
  DependencyDecodeStatus status = DependencyDecodeStatus::Ok;
  /** Token whose row failed; 0 for sentence-level failures. */
  size_t errorIndex = 0;
  DependencyTree tree;
};

}
