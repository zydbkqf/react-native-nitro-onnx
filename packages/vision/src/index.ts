// ------------------------------------------------------------------------------
// Public entry point for @react-native-nitro-onnx/vision.
//
// One install, one surface: a detector that owns its session, its preprocessing
// plan and its label table. Pixels and tensors stay native; JavaScript only
// hands bytes or a path in and gets boxes out.
// ------------------------------------------------------------------------------

import { NitroModules } from "react-native-nitro-modules";
import type { OnnxVision } from "./specs/OnnxVision.nitro.js";
import { asVisionRejection } from "./errors.js";

export type { ErrorCode } from "./errors.js";
export { VisionError, wrapError } from "./errors.js";

export type {
  VisionPlatforms,
  PixelFormat,
  ImageSpec,
  Image,
  TensorLayout,
  ResizeMode,
  Interpolation,
  AlphaAssociation,
  AlphaMode,
  ColorSpace,
  ColorRange,
  ColorMatrix,
  NormalizeConfig,
  CropBox,
  OptimizationLevel,
  ProviderOption,
  EpPreference,
  SessionConfig,
  DetectorInput,
  DetectorConfig,
  DetectorState,
  DetectorType,
  DocumentMaskActivation,
  DocumentMaskRegion,
  DocumentMaskConfig,
  Detection,
  Keypoint,
  Point,
  Box,
  BoxOrigin,
  Quad,
  CoordinateSpace,
  DetectOptions,
  Detector,
  Segmentation,
  SegmenterConfig,
  SegmentOptions,
  Segmenter,
  RectifyOptions,
  TextRegion,
  TextLine,
  OcrInput,
  OcrConfig,
  OcrClassifierConfig,
  Ocr,
  EmbeddingPooling,
  EmbeddingOutputConfig,
  EmbedderConfig,
  Embedding,
  ImageEmbedder,
  FaceRegion,
  FaceRecognizerConfig,
  FaceRecognizer,
  OnnxVision,
} from "./specs/OnnxVision.nitro.js";

// Rejections leave the native bridge as a plain Error carrying the wire prefix;
// this helper parses it back into a `VisionError`. Hybrid objects are wrapped
// in place by shadowing their methods on the object itself: a Proxy would hide
// the JSI NativeState and fail when the hybrid is passed back to native.
function wrapHybrid<T extends object>(object: T): T {
  const prototype = Object.getPrototypeOf(object);
  const descriptors = Object.assign(
    {},
    prototype ? Object.getOwnPropertyDescriptors(prototype) : {},
    Object.getOwnPropertyDescriptors(object),
  );
  for (const [key, descriptor] of Object.entries(descriptors)) {
    if (key === "constructor" || typeof descriptor.value !== "function") {
      continue;
    }
    const method = descriptor.value as (...args: unknown[]) => unknown;
    Object.defineProperty(object, key, {
      configurable: true,
      writable: true,
      value: (...args: unknown[]) => {
        const result = method.apply(object, args);
        if (result instanceof Promise) {
          return asVisionRejection(result);
        }
        if (result !== null && typeof result === "object" && !Array.isArray(result)) {
          return wrapHybrid(result);
        }
        return result;
      },
    });
  }
  return object;
}

/** The shared module: everything else hangs off it. */
export function getOnnxVision(): OnnxVision {
  const raw = NitroModules.createHybridObject<OnnxVision>("OnnxVision");
  return wrapHybrid(raw);
}
