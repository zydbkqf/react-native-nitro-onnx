#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "model/AdapterPtr.hpp"
#include "model/EnginePostProcess.hpp"
#include "model/ModelContract.hpp"
#include "punctuation/PunctuationOutput.hpp"

#include "nitro_onnx/session/native_session.hpp"

namespace nitro::onnx::text {

// DistilBERT WordPiece punctuation restoration: five raw classes per real word,
// aggregated simple/first/max and remapped onto the frozen five-label contract
// through the config labelMap. The object layer selects the legacy char-level
// engine when no tokenizer is configured.
class PunctuationWordEngine {
 public:
  static std::shared_ptr<PunctuationWordEngine> create(
      std::shared_ptr<::nitro_onnx::session::NativeSession> session, AdapterPtr adapter,
      ModelContract contract, ModelConfig config, NerAggregation aggregation);

  PunctuationOutput restore(std::string_view utf8);

 private:
  PunctuationWordEngine(std::shared_ptr<::nitro_onnx::session::NativeSession> session,
                        AdapterPtr adapter, ModelContract contract, ModelConfig config,
                        NerAggregation aggregation);

  std::shared_ptr<::nitro_onnx::session::NativeSession> session_;
  AdapterPtr adapter_;
  ModelContract contract_;
  ModelConfig config_;
  NerAggregation aggregation_;
};

}  // namespace nitro::onnx::text
