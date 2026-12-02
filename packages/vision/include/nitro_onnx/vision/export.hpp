#pragma once

// Vision is built with -fvisibility=hidden. Every public class and free
// function carries this attribute so a later switch to a shared library does
// not change the source.
#if defined(NITRO_ONNX_VISION_BUILD)
#define NITRO_ONNX_VISION_API __attribute__((visibility("default")))
#else
#define NITRO_ONNX_VISION_API
#endif
