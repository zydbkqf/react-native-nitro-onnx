#pragma once

// Same rule as vision: the library is built with -fvisibility=hidden, so every
// public symbol carries the attribute and a later switch to a shared library
// does not have to touch the sources.
#if defined(NITRO_ONNX_MODELS_BUILD)
#define NITRO_ONNX_MODELS_API __attribute__((visibility("default")))
#else
#define NITRO_ONNX_MODELS_API
#endif
