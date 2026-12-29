#include "nitro_onnx/session/serialized_session.hpp"

#include <mutex>

namespace nitro_onnx::session {
namespace {

class SerializedSession final : public NativeSession {
 public:
  explicit SerializedSession(std::shared_ptr<NativeSession> inner) : inner_(std::move(inner)) {}

  const char* apiVersion() const noexcept override { return inner_->apiVersion(); }

  const std::vector<core::TensorInfo>& inputs() const override { return inner_->inputs(); }

  const std::vector<core::TensorInfo>& outputs() const override { return inner_->outputs(); }

  std::vector<std::string> activeProviders() const override { return inner_->activeProviders(); }

  void finishProfiling() override {
    std::lock_guard<std::mutex> guard(mutex_);
    inner_->finishProfiling();
  }

  std::vector<core::ExecutionEvidence> executionEvidence() const override {
    std::lock_guard<std::mutex> guard(mutex_);
    return inner_->executionEvidence();
  }

  std::vector<core::ExecutionEvidence> finishProfilingAndGetEvidence() override {
    std::lock_guard<std::mutex> guard(mutex_);
    return inner_->finishProfilingAndGetEvidence();
  }

  core::NativeResult<std::vector<core::Tensor>> run(
      const std::vector<std::string>& names, const std::vector<core::TensorView>& views,
      const std::vector<std::string>& outputNames) const override {
    std::lock_guard<std::mutex> guard(mutex_);
    return inner_->run(names, views, outputNames);
  }

 private:
  std::shared_ptr<NativeSession> inner_;
  mutable std::mutex mutex_;
};

}  // namespace

std::shared_ptr<NativeSession> serializedSession(std::shared_ptr<NativeSession> session) {
  if (session == nullptr) {
    return nullptr;
  }
  return std::make_shared<SerializedSession>(std::move(session));
}

}  // namespace nitro_onnx::session
