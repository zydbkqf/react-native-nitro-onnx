// ------------------------------------------------------------------------------
// Public entry point for @react-native-nitro-onnx/vision.
//
// One package, three Nitro modules and one JS surface: installing this package
// is enough to decode an image, preprocess it, run a model through ONNX Runtime,
// and go from pixels to detections in a single call. The C++ layers behind them
// keep their own namespaces and headers; only the distribution was merged.
// ------------------------------------------------------------------------------

import { NitroModules } from "react-native-nitro-modules";
import type { OnnxVision } from "./specs/OnnxVision.nitro.js";
import type { OnnxSession } from "./specs/OnnxSession.nitro.js";
import type { OnnxIntegration } from "./specs/OnnxIntegration.nitro.js";

export { runOnImage } from "./runOnImage.js";
export type { RunOnImageOptions } from "./runOnImage.js";
export { runOnImageNative } from "./runOnImageNative.js";
export type { NativeRunOnImageOptions } from "./runOnImageNative.js";
export { checkModelInput, describeMismatch } from "./contract.js";
export type { InputCheck, InputIssue, TensorLike } from "./contract.js";

// TensorDType is exported once, from its single definition in the image spec.
export type {
  VisionPlatforms,
  PixelFormat,
  ImageSpec,
  Image,
  TensorDType,
  TensorLayout,
  ImageGeometry,
  ImageTensor,
  TensorSpec,
  ResizeMode,
  Interpolation,
  AlphaAssociation,
  AlphaMode,
  ColorMatrix,
  NormalizeConfig,
  PipelineConfig,
  ImagePipeline,
  ImageContainer,
  OrientationPolicy,
  DecodeOptions,
  ImageCodec,
  OnnxVision,
} from "./specs/OnnxVision.nitro.js";

export type {
  SessionPlatforms,
  TensorInfo,
  TensorData,
  ProviderOption,
  EpPreference,
  OptimizationLevel,
  SessionConfig,
  ProviderInfo,
  Session,
  OnnxSession,
} from "./specs/OnnxSession.nitro.js";

export type {
  DetectOptions,
  Detection,
  OnnxIntegration,
  RunOutput,
  RunOnImageResult,
} from "./specs/OnnxIntegration.nitro.js";

/** The shared image module: codec and pipelines hang off it. */
export function getOnnxVision(): OnnxVision {
  return NitroModules.createHybridObject<OnnxVision>("OnnxVision");
}

/** Sessions are created here and owned by the caller; there is no session table. */
export function getOnnxSession(): OnnxSession {
  return NitroModules.createHybridObject<OnnxSession>("OnnxSession");
}

/** The native chain that keeps the intermediate tensor out of JavaScript. */
export function getOnnxIntegration(): OnnxIntegration {
  return NitroModules.createHybridObject<OnnxIntegration>("OnnxIntegration");
}
