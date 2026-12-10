// Build without the tokenizer component: the object stays registered so the
// Nitro autolinking unit can construct it, but every task rejects. Hosts are
// expected to tokenize themselves and drive the model tasks with ids.
#include "NitroTextTokenizer.hpp"

#include "TextErrors.hpp"
#include "jieba/jieba_adapter.hpp"

namespace margelo::nitro::onnx::text {

namespace {

using ::nitro::onnx::text::TextErrorCode;
using ::nitro::onnx::text::TextException;

std::exception_ptr unsupported() {
  return std::make_exception_ptr(
      TextException(TextErrorCode::UnsupportedTask,
                    "tokenizer component is not compiled in; pass ids to the model tasks instead"));
}

}  // namespace

NitroTextTokenizer::NitroTextTokenizer() : HybridObject(TAG) {}

NitroTextTokenizer::~NitroTextTokenizer() = default;

std::shared_ptr<Promise<void>> NitroTextTokenizer::load(const TextTokenizerConfig&) {
  return Promise<void>::rejected(unsupported());
}

bool NitroTextTokenizer::isLoaded() {
  return false;
}

std::shared_ptr<Promise<EncodedBatch>> NitroTextTokenizer::encode(const std::vector<std::string>&,
                                                                  const std::optional<EncodeOptions>&) {
  return Promise<EncodedBatch>::rejected(unsupported());
}

std::shared_ptr<Promise<std::vector<std::string>>> NitroTextTokenizer::decode(const DecodeInput&,
                                                                              const std::optional<DecodeOptions>&) {
  return Promise<std::vector<std::string>>::rejected(unsupported());
}

std::shared_ptr<Promise<std::vector<std::vector<PosToken>>>> NitroTextTokenizer::segment(
    const std::vector<std::string>&, const std::optional<SegmentOptions>&) {
  return Promise<std::vector<std::vector<PosToken>>>::rejected(unsupported());
}

std::shared_ptr<Promise<void>> NitroTextTokenizer::unload() {
  return Promise<void>::rejected(unsupported());
}

void NitroTextTokenizer::assertLoaded() {}

void NitroTextTokenizer::assertNoRunInFlight() {}

}  // namespace margelo::nitro::onnx::text
