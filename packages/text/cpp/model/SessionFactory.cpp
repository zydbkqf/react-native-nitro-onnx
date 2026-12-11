#include "SessionFactory.hpp"

#include "TextErrors.hpp"
#include "platform/ModelBytes.hpp"

#include "nitro_onnx/core/error.hpp"
#include "nitro_onnx/core/session.hpp"
#include "nitro_onnx/core/session_options.hpp"
#include "nitro_onnx/session/serialized_session.hpp"

namespace nitro::onnx::text {

namespace core = ::nitro_onnx::core;
namespace ns = ::nitro_onnx::session;

LoadedModelSession loadTextModelSession(const ::margelo::nitro::onnx::text::ModelPath& path) {
  // Bytes, not a file path: core parses them and never keeps the buffer, and
  // this is the only source form every `ModelPath.base` can produce.
  return loadTextModelSession(platform::readModelBytes(path));
}

LoadedModelSession loadTextModelSession(const std::string& bytes) {
  // P0 text tasks run on the CPU provider only: an EP override would need a
  // materialized path and a provider registry, neither of which the text
  // config carries (design §6.2).
  const core::SessionOptions options;

  LoadedModelSession loaded;
  try {
    auto session = std::make_shared<core::Session>(bytes.data(), bytes.size(), options);
    loaded.metadata = session->metadata();
    loaded.session = ns::serializedSession(ns::coreBackedSession(std::move(session)));
  } catch (const core::Error& error) {
    throw TextException(TextErrorCode::ModelLoadFailed, error.what());
  } catch (const std::exception& error) {
    throw TextException(TextErrorCode::ModelLoadFailed, error.what());
  }
  return loaded;
}

}  // namespace nitro::onnx::text
