#include "nitro_onnx/integration/embedder_stage.hpp"

#if defined(NITRO_ONNX_INTEGRATION_HAVE_ANYMAP)

#include <cstdint>
#include <string>
#include <utility>
#include <variant>

#include <NitroModules/AnyMap.hpp>

namespace nitro_onnx::integration {
namespace {

using margelo::nitro::AnyArray;
using margelo::nitro::AnyMap;
using margelo::nitro::AnyValue;

}  // namespace

EmbedderStage::EmbedderStage(std::shared_ptr<IEmbedderBackend> backend): backend_(std::move(backend)) {}

core::NativeStatus EmbedderStage::run(const std::shared_ptr<vision::NativeImage>& image,
                                      const std::shared_ptr<AnyMap>& context,
                                      vision::IPayloadSink* sink) {
  if (backend_ == nullptr) {
    return core::NativeError{core::Error::Code::InvalidArgument, "embedder stage has no backend"};
  }
  if (image == nullptr) {
    return core::NativeError{core::Error::Code::InvalidArgument, "embedder stage got a null image"};
  }
  if (context == nullptr) {
    return core::NativeError{core::Error::Code::InvalidArgument,
                             "embedder stage got a null context"};
  }

  // Checked before the model runs: a sink-less call would burn the inference and
  // then have nowhere to put the vector.
  if (sink == nullptr) {
    return core::NativeError{core::Error::Code::InvalidArgument,
                             "embedder stage needs a payload sink: a vector cannot ride the JSON context"};
  }

  core::NativeResult<std::vector<float>> result = backend_->embed(image);
  if (const auto* error = std::get_if<core::NativeError>(&result); error != nullptr) {
    return *error;
  }

  writeEmbedding(*sink, std::get<std::vector<float>>(result));
  return std::monostate{};
}

void writeEmbedding(vision::IPayloadSink& sink, const std::vector<float>& values) {
  vision::TensorBlob blob;
  blob.key = std::string(stage_keys::kEmbedding);
  blob.rows = 1;
  blob.dims = static_cast<std::uint32_t>(values.size());
  blob.values = values;
  sink.write(std::move(blob));
}

}  // namespace nitro_onnx::integration

#endif  // NITRO_ONNX_INTEGRATION_HAVE_ANYMAP
