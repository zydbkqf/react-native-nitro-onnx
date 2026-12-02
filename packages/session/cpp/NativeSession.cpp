#include "nitro_onnx/session/native_session.hpp"

#include <HybridSessionSpec.hpp>

#include <exception>
#include <memory>
#include <vector>

#include "CoreBackedSession.hpp"
#include "SessionObject.hpp"

namespace nitro_onnx::session {

std::shared_ptr<NativeSession> nativeSession(
    const std::shared_ptr<margelo::nitro::onnx::session::HybridSessionSpec>& session) {
  if (!session) {
    return nullptr;
  }
  // The cast runs inside the package that created the object, so the concrete
  // type's type information is not duplicated across libraries.
  auto object = std::dynamic_pointer_cast<margelo::nitro::onnx::session::SessionObject>(session);
  if (!object || !object->coreSession()) {
    return nullptr;
  }
  return std::make_shared<CoreBackedSession>(object->coreSession());
}

}  // namespace nitro_onnx::session
