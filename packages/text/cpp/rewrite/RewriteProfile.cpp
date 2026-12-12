#include "rewrite/RewriteProfile.hpp"

#include "TextErrors.hpp"

namespace nitro::onnx::text {

namespace {

void encodeOrThrow(const TokenizerAdapter& tokenizer, const std::string& text, TokenizedSequence& out) {
  const TokenizerError error = tokenizer.encode(text, /*addSpecialTokens=*/false, out);
  switch (error) {
    case TokenizerError::None:
      return;
    case TokenizerError::InputTooLong:
      throw TextException(TextErrorCode::InputTooLong,
                          "the tokenizer refused " + std::to_string(text.size()) + " bytes of input");
    case TokenizerError::InvalidUtf8Input:
      throw TextException(TextErrorCode::InvalidUnicodeInput, "the sentence is not valid UTF-8");
    case TokenizerError::AbiMismatch:
      // The archive was built against a different header: a packaging fault, and
      // it must not be reported as a bad sentence.
      throw TextException(TextErrorCode::TokenizerAbiMismatch,
                          "the tokenizer library was built against a different ABI");
    default:
      throw TextException(TextErrorCode::InvalidInput,
                          std::string("the tokenizer could not encode the sentence: ") + toString(error));
  }
}

}  // namespace

RewriteProfile::RewriteProfile(const Seq2SeqEngine& engine, const TokenizerAdapter& tokenizer, RewriteConfig config)
    : engine_(engine), tokenizer_(tokenizer), config_(std::move(config)) {}

RewriteResult RewriteProfile::rewrite(std::string_view text, const std::function<bool()>& cancelled) const {
  if (text.empty()) {
    throw TextException(TextErrorCode::EmptyText, "the sentence to rewrite is empty");
  }

  std::string prompt;
  prompt.reserve(config_.promptPrefix.size() + text.size());
  prompt.append(config_.promptPrefix);
  prompt.append(text);

  TokenizedSequence encoded;
  encodeOrThrow(tokenizer_, prompt, encoded);

  Seq2SeqRequest request;
  request.sourceIds = encoded.ids;
  request.cancelled = cancelled;
  if (config_.appendSourceEos) {
    // mT5/T5 expect the source to end with eos. The id comes from the same
    // catalog entry the engine reads, not from the tokenizer: one id can be a
    // separator here and a start token elsewhere.
    request.sourceIds.push_back(config_.sourceEosId);
  }

  const Seq2SeqResult decoded = engine_.run(request);

  RewriteResult result;
  if (decoded.finish == Seq2SeqFinish::MaxNewTokens) {
    // Half a sentence decoded is not "a shorter correction", it is an unknown
    // one. Return the input and say so.
    result.text.assign(text);
    result.truncated = true;
    return result;
  }

  std::string rewritten;
  if (tokenizer_.decode(decoded.ids, /*skipSpecialTokens=*/true, rewritten) != TokenizerError::None) {
    result.text.assign(text);
    result.decodeFailed = true;
    return result;
  }
  GuardedSentence guarded = guardRewriteOutput(text, std::move(rewritten));
  result.text = std::move(guarded.text);
  result.guard = guarded.guard;
  return result;
}

}  // namespace nitro::onnx::text