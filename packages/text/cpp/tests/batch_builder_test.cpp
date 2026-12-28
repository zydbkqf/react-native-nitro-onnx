// Batch rectangle + padding (§6.2, §6.4). Needs a real tokenizer because the
// builder encodes through the adapter, so this links the Rust archive.
//
// Build:  cmake -S packages/text -B /tmp/text-build -DNITRO_ONNX_TEXT_BUILD_TESTS=ON
// Run:    /tmp/text-build/batch_builder_test

#include "model/TextBatchBuilder.hpp"
#include "model/ModelContract.hpp"
#include "TextErrors.hpp"
#include "tokenizer/tokenizer_adapter.hpp"

#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#ifndef NITRO_ONNX_TEXT_FIXTURE_DIR
#define NITRO_ONNX_TEXT_FIXTURE_DIR "tests/fixtures"
#endif

using namespace nitro::onnx::text;

namespace {

int g_failures = 0;

void check(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL %s\n", what);
    ++g_failures;
  }
}

std::string readFile(const std::string& path) {
  std::ifstream stream(path);
  return std::string(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
}

ModelContract contract(bool dynamicBatch, bool dynamicSequence, size_t maxBatchSize, size_t sequenceLength,
                       size_t fixedBatch) {
  ModelContract c;
  c.inputIds = "input_ids";
  c.attentionMask = "attention_mask";
  c.maxBatchSize = maxBatchSize;
  c.dynamicBatch = dynamicBatch;
  c.dynamicSequence = dynamicSequence;
  c.sequenceLength = sequenceLength;
  c.fixedBatch = fixedBatch;
  c.inputIdsDtype = ::nitro_onnx::core::DType::Int64;
  c.attentionMaskDtype = ::nitro_onnx::core::DType::Int64;
  return c;
}

// "" means accepted; otherwise the error code name.
template <typename Fn>
std::string reject(Fn&& fn) {
  try {
    fn();
    return "";
  } catch (const TextException& error) {
    return textErrorCodeName(error.code());
  }
}

}  // namespace

int main() {
  const std::string json = readFile(std::string(NITRO_ONNX_TEXT_FIXTURE_DIR) + "/tiny_bpe/tokenizer.json");
  auto adapter = TokenizerAdapter::fromJson(json);
  if (!adapter) {
    std::printf("batch_builder: cannot load tokenizer.json\n");
    return 1;
  }

  // One text, dynamic shapes: no padding, the mask is fully set.
  const auto single = buildTextBatch(*adapter, contract(true, true, 8, 64, 0), {"hello"}, "", 0, true, false);
  check(single.batchSize == 1, "single: one row");
  check(single.sequenceLength == single.lengths[0], "single: width equals the row");
  check(single.mask.size() == single.ids.size(), "single: mask covers the batch");
  for (size_t i = 0; i < single.mask.size(); ++i) {
    check(single.mask[i] == 1, "single: every cell is real");
  }

  // Two texts of different lengths: the shorter row is padded and its mask ends.
  const auto padded = buildTextBatch(*adapter, contract(true, true, 8, 64, 0),
                                     {"hello world", "hi"}, "", 0, true, false);
  check(padded.batchSize == 2, "pair: two rows");
  check(padded.sequenceLength == std::max(padded.lengths[0], padded.lengths[1]), "pair: width is the longest row");
  check(padded.ids.size() == 2 * padded.sequenceLength, "pair: ids are rectangular");
  const size_t shortRow = padded.lengths[0] >= padded.lengths[1] ? 1 : 0;
  const size_t shortLen = padded.lengths[shortRow];
  for (size_t p = shortLen; p < padded.sequenceLength; ++p) {
    check(padded.mask[shortRow * padded.sequenceLength + p] == 0, "pair: padding is masked out");
    check(padded.ids[shortRow * padded.sequenceLength + p] == 0, "pair: padding carries the pad id");
  }

  // Padding without a pad id is refused rather than guessed.
  check(reject([&] {
          buildTextBatch(*adapter, contract(true, true, 8, 64, 0), {"hello world", "hi"}, "", 0, false, false);
        }) == "CONFIG_INVALID",
        "pair without pad id is CONFIG_INVALID");

  // A single row also needs the pad id when the model has a fixed width.
  check(reject([&] {
          buildTextBatch(*adapter, contract(true, false, 8, 64, 0), {"hi"}, "", 0, false, false);
        }) == "CONFIG_INVALID",
        "fixed width without pad id is CONFIG_INVALID");

  // Longer than the model's cap.
  check(reject([&] {
          buildTextBatch(*adapter, contract(true, true, 8, 1, 0), {"hello world"}, "", 0, true, false);
        }) == "INPUT_TOO_LONG",
        "a row past the cap is INPUT_TOO_LONG");

  // More rows than the contract allows.
  check(reject([&] {
          buildTextBatch(*adapter, contract(true, true, 1, 64, 0), {"a", "b"}, "", 0, true, false);
        }) == "BATCH_TOO_LARGE",
        "too many rows is BATCH_TOO_LARGE");

  // Nothing to encode.
  check(reject([&] { buildTextBatch(*adapter, contract(true, true, 8, 64, 0), {}, "", 0, true, false); }) ==
            "INVALID_INPUT",
        "empty texts is INVALID_INPUT");

  // A fixed batch above the given rows fills the tail with masked pad rows.
  const auto fixed = buildTextBatch(*adapter, contract(false, true, 4, 64, 2), {"hello"}, "", 0, true, false);
  check(fixed.batchSize == 2, "fixed: batch follows the model");
  check(fixed.lengths[1] == 0, "fixed: the spare row is empty");
  for (size_t p = 0; p < fixed.sequenceLength; ++p) {
    check(fixed.mask[fixed.sequenceLength + p] == 0, "fixed: the spare row is masked out");
  }

  // The ids path must obey the same sequence rule as the text path; it has no
  // truncation of its own, so width is checked against the contract.
  const auto idsExact = buildBatchFromIds(contract(true, false, 8, 4, 0), {{1, 2, 3, 4}}, nullptr, 0, false, false);
  check(idsExact.batchSize == 1 && idsExact.sequenceLength == 4, "ids: exact fixed width is accepted");
  check(reject([&] { buildBatchFromIds(contract(true, false, 8, 4, 0), {{1, 2, 3}}, nullptr, 0, false, false); }) ==
            "MODEL_CONTRACT_MISMATCH",
        "ids: short of a fixed width is MODEL_CONTRACT_MISMATCH");
  check(reject([&] { buildBatchFromIds(contract(true, true, 8, 4, 0), {{1, 2, 3, 4, 5}}, nullptr, 0, false, false); }) ==
            "INPUT_TOO_LONG",
        "ids: wider than the cap is INPUT_TOO_LONG");
  const auto idsUnknown = buildBatchFromIds(contract(true, true, 8, 0, 0), {{1, 2, 3, 4, 5}}, nullptr, 0, false, false);
  check(idsUnknown.sequenceLength == 5, "ids: an undeclared width accepts any row");
  check(reject([&] { buildBatchFromIds(contract(true, true, 8, 4, 0), {{1, 2}, {3}}, nullptr, 0, false, false); }) ==
            "INVALID_INPUT",
        "ids: ragged rows are INVALID_INPUT");

  if (g_failures != 0) {
    std::fprintf(stderr, "%d check(s) failed\n", g_failures);
    return 1;
  }
  std::printf("batch_builder_test ok\n");
  return 0;
}
