#pragma once

// The session facade is the part of core a consumer calls directly, so on a
// shared-library build these symbols have to leave the hidden visibility the
// rest of core is compiled with. Same shape as core/export.hpp on purpose.
#if defined(NITRO_ONNX_SESSION_BUILD)
#define NITRO_ONNX_SESSION_API __attribute__((visibility("default")))
#else
#define NITRO_ONNX_SESSION_API
#endif
