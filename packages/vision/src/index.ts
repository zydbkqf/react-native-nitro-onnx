// ------------------------------------------------------------------------------
// Public entry point for @react-native-nitro-onnx/vision.
// ------------------------------------------------------------------------------

import { NitroModules } from "react-native-nitro-modules";
import type { OnnxVision } from "./specs/OnnxVision.nitro.js";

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

/**
 * Get the shared OnnxVision Nitro module instance. Codec and pipelines are
 * cheap to create; models live in other packages.
 */
export function getOnnxVision(): OnnxVision {
  return NitroModules.createHybridObject<OnnxVision>("NitroOnnxVision");
}
