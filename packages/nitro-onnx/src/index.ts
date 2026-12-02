// ------------------------------------------------------------------------------
// Public entry point for react-native-nitro-onnx.
//
// This package is the facade: the implementation lives in the domain packages
// (@react-native-nitro-onnx/speech today, vision / text later). Keep this file a
// single re-export statement - scripts/build.js emits it verbatim as both
// lib/index.js (must stay valid JavaScript) and lib/index.d.ts.
// ------------------------------------------------------------------------------

export * from "@react-native-nitro-onnx/speech";
