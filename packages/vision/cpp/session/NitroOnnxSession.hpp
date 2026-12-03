// ------------------------------------------------------------------------------
// Root Nitro object of @react-native-nitro-onnx/session.
//
// Its only jobs are building core::Session handles and reporting what the
// runtime can do. Model parsing and provider probing both block, so both run
// off the JS thread.
// ------------------------------------------------------------------------------
#pragma once

#include <HybridOnnxSessionSpec.hpp>

#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace margelo::nitro::onnx::vision {

class NitroOnnxSession final : public HybridOnnxSessionSpec {
 public:
  NitroOnnxSession() : HybridObject(TAG) {}
  ~NitroOnnxSession() override = default;

  std::string getVersion() override;

  std::shared_ptr<Promise<std::shared_ptr<HybridSessionSpec>>> createSession(
      const std::string& modelPath, const std::optional<SessionConfig>& config) override;

  std::shared_ptr<Promise<std::shared_ptr<HybridSessionSpec>>> createSessionFromBytes(
      const std::shared_ptr<ArrayBuffer>& bytes,
      const std::optional<SessionConfig>& config) override;

  std::shared_ptr<Promise<std::vector<ProviderInfo>>> listProviders() override;
};

}  // namespace margelo::nitro::onnx::vision
