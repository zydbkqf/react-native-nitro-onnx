#pragma once

#include "onnxruntime_c_api.h"

#include "nitro_onnx/core/metadata.hpp"

namespace nitro_onnx::core::detail {

ModelMetadata readMetadata(const OrtSession* session);

}  // namespace nitro_onnx::core::detail
