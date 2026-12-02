// ------------------------------------------------------------------------------
// Public entry point for @react-native-nitro-onnx/session.
// ------------------------------------------------------------------------------

import { NitroModules } from "react-native-nitro-modules";
import type { OnnxSession } from "./specs/OnnxSession.nitro.js";

export type {
  SessionPlatforms,
  TensorDType,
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

/**
 * Get the shared OnnxSession Nitro module instance. Sessions are created by
 * this module and owned by the caller; there is no global session table.
 */
export function getOnnxSession(): OnnxSession {
  return NitroModules.createHybridObject<OnnxSession>("NitroOnnxSession");
}
