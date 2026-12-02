#include "nitro_onnx/session/native_session.hpp"

#include <HybridSessionSpec.hpp>

#include <exception>
#include <memory>
#include <mutex>
#include <vector>

#include "CoreBackedSession.hpp"
#include "SessionObject.hpp"

namespace margelo::nitro::onnx::session {

std::shared_ptr<nitro_onnx::session::NativeSession> SessionObject::nativeHandle() const {
  const std::lock_guard<std::mutex> lock(nativeMutex_);
  if (!native_) {
    native_ = std::make_shared<nitro_onnx::session::CoreBackedSession>(session_);
  }
  return native_;
}

}  // namespace margelo::nitro::onnx::session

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
  return object->nativeHandle();
}

}  // namespace nitro_onnx::session
