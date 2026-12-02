// ------------------------------------------------------------------------------
// Public entry point for @react-native-nitro-onnx/integration.
//
// Two faces, one contract: the C++ header composes the two packages natively
// (nitro_onnx/integration/run_on_image.hpp), and this module composes them in
// JavaScript for React Native callers.
// ------------------------------------------------------------------------------

import { NitroModules } from "react-native-nitro-modules";
import type { OnnxIntegration } from "./specs/OnnxIntegration.nitro.js";

export { runOnImage } from "./runOnImage.js";
export type { RunOnImageOptions } from "./runOnImage.js";
export { runOnImageNative } from "./runOnImageNative.js";
export type { NativeRunOnImageOptions } from "./runOnImageNative.js";

export type {
  OnnxIntegration,
  RunOutput,
  RunOnImageResult,
} from "./specs/OnnxIntegration.nitro.js";

export { checkModelInput, describeMismatch } from "./contract.js";
export type { InputCheck, InputIssue, TensorLike } from "./contract.js";

/**
 * Get the OnnxIntegration module. It is the only object in this package that
 * lives in native code: the JavaScript `runOnImage` above composes the two
 * packages across the bridge, this one composes them behind it.
 */
export function getOnnxIntegration(): OnnxIntegration {
  return NitroModules.createHybridObject<OnnxIntegration>("NitroOnnxIntegration");
}
