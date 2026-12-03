// ------------------------------------------------------------------------------
// Public entry point for @react-native-nitro-onnx/vision.
//
// One install, one surface: a detector that owns its session, its preprocessing
// plan and its label table. Pixels and tensors stay native; JavaScript only
// hands bytes or a path in and gets boxes out.
// ------------------------------------------------------------------------------

import { NitroModules } from "react-native-nitro-modules";
import type { OnnxVision } from "./specs/OnnxVision.nitro.js";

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

/** The shared module: everything else hangs off it. */
export function getOnnxVision(): OnnxVision {
  return NitroModules.createHybridObject<OnnxVision>("OnnxVision");
}
