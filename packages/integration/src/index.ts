// ------------------------------------------------------------------------------
// Public entry point for @react-native-nitro-onnx/integration.
//
// Two faces, one contract: the C++ header composes the two packages natively
// (nitro_onnx/integration/run_on_image.hpp), and this module composes them in
// JavaScript for React Native callers.
// ------------------------------------------------------------------------------

export { runOnImage } from "./runOnImage.js";
export type { RunOnImageOptions } from "./runOnImage.js";

export { checkModelInput, describeMismatch } from "./contract.js";
export type { InputCheck, InputIssue, TensorLike } from "./contract.js";
