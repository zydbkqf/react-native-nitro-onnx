// Minimal nnapi_provider_factory.h for out-of-tree sherpa-onnx builds.
//
// onnxruntime ships this header in its source tree
// (include/onnxruntime/core/providers/nnapi/). The forked build only needs the
// single entry point below; the declaration matches the upstream signature.
#ifndef NNAPI_PROVIDER_FACTORY_H_
#define NNAPI_PROVIDER_FACTORY_H_

#include "onnxruntime_c_api.h"

#ifdef __cplusplus
extern "C" {
#endif

ORT_API2_STATUS(OrtSessionOptionsAppendExecutionProvider_Nnapi,
                _In_ OrtSessionOptions * options, uint32_t nnapi_flags);

#ifdef __cplusplus
}
#endif

#endif  // NNAPI_PROVIDER_FACTORY_H_
