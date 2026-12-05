#pragma once

// Same visibility rule as the vision package: built with -fvisibility=hidden,
// so every public class and free function is marked here at the declaration.
#if defined(NITRO_ONNX_VISION_CAMERA_BUILD)
#define NITRO_ONNX_VISION_CAMERA_API __attribute__((visibility("default")))
#else
#define NITRO_ONNX_VISION_CAMERA_API
#endif
