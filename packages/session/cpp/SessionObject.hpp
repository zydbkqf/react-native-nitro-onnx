// ------------------------------------------------------------------------------
// The Nitro object that owns one core::Session.
//
// The session itself carries no JavaScript state: every call marshals its
// arguments into owned native storage first, so a worker thread never reads
// memory the JS runtime could collect or move underneath it.
// ------------------------------------------------------------------------------
#pragma once

#include <HybridSessionSpec.hpp>

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "nitro_onnx/core/session.hpp"

namespace margelo::nitro::onnx::session {

class SessionObject final : public HybridSessionSpec {
 public:
  static constexpr auto TAG = "Session";

  explicit SessionObject(std::shared_ptr<nitro_onnx::core::Session> session);

  // Shared with the native handle so a task that is already running keeps the
  // session alive after JavaScript drops the object.
  const std::shared_ptr<nitro_onnx::core::Session>& coreSession() const noexcept;

  std::vector<TensorInfo> getInputs() override;
  std::vector<TensorInfo> getOutputs() override;
  std::vector<std::string> getActiveProviders() override;

  std::shared_ptr<Promise<std::vector<TensorData>>> run(
      const std::vector<TensorData>& inputs,
      const std::optional<std::vector<std::string>>& outputNames) override;

 private:
  std::shared_ptr<nitro_onnx::core::Session> session_;
};

}  // namespace margelo::nitro::onnx::session
