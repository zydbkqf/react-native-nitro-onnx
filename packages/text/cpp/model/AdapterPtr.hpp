#pragma once

#include <cstddef>
#include <memory>

#ifdef NITRO_ONNX_TEXT_HAS_TOKENIZERS

#include "tokenizer/tokenizer_adapter.hpp"

namespace nitro::onnx::text {

using AdapterPtr = std::unique_ptr<TokenizerAdapter>;

}  // namespace nitro::onnx::text

#else

namespace nitro::onnx::text {

class TokenizerAdapter;

// Stand-in for the unique_ptr when the adapter is not compiled in: every text
// entry point throws before touching it, but the engine members and their
// destructors still have to be well-formed.
struct AdapterPtr {
  AdapterPtr() = default;
  AdapterPtr(std::nullptr_t) {}
  explicit operator bool() const { return false; }
  TokenizerAdapter* get() const { return nullptr; }
  TokenizerAdapter* operator->() const { return nullptr; }
  void reset() {}
};

}  // namespace nitro::onnx::text

#endif
