#pragma once

// Integration is built with -fvisibility=hidden, matching vision and core, so a
// later switch to a shared library does not change the source.
#if defined(NITRO_ONNX_INTEGRATION_BUILD)
#define NITRO_ONNX_INTEGRATION_API __attribute__((visibility("default")))
#else
#define NITRO_ONNX_INTEGRATION_API
#endif
