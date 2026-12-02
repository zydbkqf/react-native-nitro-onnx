#include "CoreBackedSession.hpp"

namespace nitro_onnx::session {

std::shared_ptr<NativeSession> coreBackedSession(std::shared_ptr<core::Session> session) {
  if (!session) {
    return nullptr;
  }
  return std::make_shared<CoreBackedSession>(std::move(session));
}

}  // namespace nitro_onnx::session
