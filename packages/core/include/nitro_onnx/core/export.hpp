#pragma once

// Core is built with -fvisibility=hidden. Every public class and free function
// carries this attribute so a later switch to a shared library does not change
// the source.
#if defined(NITRO_ONNX_CORE_BUILD)
#define NITRO_ONNX_CORE_API __attribute__((visibility("default")))
#else
#define NITRO_ONNX_CORE_API
#endif
