// ------------------------------------------------------------------------------
// Nitro TypeScript specifications for @react-native-nitro-onnx/session.
//
// This is the JavaScript face of core::Session. Tensors cross the boundary as
// plain structures (`shape` / `dtype` / `data`), never as hybrid objects: the
// vision package produces exactly this shape, so an image tensor can reach
// `run()` without an intermediate conversion stage.
//
// `run` is asynchronous on purpose. ONNX Runtime's run is synchronous and
// blocks for as long as the model takes, so doing it inline would freeze the
// JS thread. The binding copies JS-owned buffers into native storage before it
// dispatches, because a JS ArrayBuffer is only readable from the JS thread and
// a worker thread must never touch the caller's memory.
// ------------------------------------------------------------------------------

import type { HybridObject } from "react-native-nitro-modules";
import type { TensorDType } from "./OnnxVision.nitro";

/** Both platforms implement session objects in C++. */
export type SessionPlatforms = { ios: "c++"; android: "c++" };

// TensorDType is owned by the image side of the package: one definition, imported
// here rather than duplicated. Two copies with the same members used to be a
// latent trap — adding a dtype to one spec would have silently redefined the
// other's wire format.
export type { TensorDType } from "./OnnxVision.nitro";

/**
 * What the model declares. `shape` entries are -1 where the dimension is
 * dynamic, so a caller can size its buffers before the first run.
 */
export interface TensorInfo {
  name: string;
  dtype: TensorDType;
  shape: number[];
}

/**
 * A tensor on the wire. `data` holds `product(shape) * elementSize(dtype)`
 * bytes in row-major order with no padding; the native side validates that
 * length instead of guessing.
 */
export interface TensorData {
  name: string;
  dtype: TensorDType;
  shape: number[];
  data: ArrayBuffer;
}

/** A provider option forwarded verbatim to ONNX Runtime, e.g. QNN's "backend_path". */
export interface ProviderOption {
  key: string;
  value: string;
}

/**
 * Preference order, first entry wins. CPU is appended last when the list does
 * not name it, so an unavailable accelerator degrades instead of failing.
 * `required` covers availability and initialization only; ONNX Runtime may
 * still place nodes it cannot run on CPU.
 */
export interface EpPreference {
  name: string;
  required?: boolean;
  options?: ProviderOption[];
}

export type OptimizationLevel = "disabled" | "basic" | "extended" | "all";

export interface SessionConfig {
  /** 0 keeps the ONNX Runtime default. Negative values are rejected. */
  intraOpThreads?: number;
  interOpThreads?: number;
  optimization?: OptimizationLevel;
  executionProviders?: EpPreference[];
}

/** A provider as the runtime reports it right now, not merely as compiled in. */
export interface ProviderInfo {
  name: string;
  vendor: string;
  device: string;
  available: boolean;
  /** Human-readable cause when `available` is false. */
  reason: string;
}

/**
 * One loaded model. Handles may be used from any thread and concurrent `run`
 * calls follow ONNX Runtime's own thread-safety contract.
 */
export interface Session extends HybridObject<SessionPlatforms> {
  readonly inputs: TensorInfo[];
  readonly outputs: TensorInfo[];
  /** Execution providers ONNX Runtime attributes to this session's IO. */
  readonly activeProviders: string[];
  /**
   * An empty `outputNames` means every model output, in metadata order.
   * Names, count, dtype, rank and fixed dimensions are validated against the
   * metadata before ONNX Runtime is called.
   */
  run(inputs: TensorData[], outputNames?: string[]): Promise<TensorData[]>;
}

export interface OnnxSession extends HybridObject<SessionPlatforms> {
  /**
   * Parses the model and builds the session off the JS thread. Model bytes are
   * only needed during construction.
   */
  createSession(modelPath: string, config?: SessionConfig): Promise<Session>;
  createSessionFromBytes(bytes: ArrayBuffer, config?: SessionConfig): Promise<Session>;
  /** Probes availability, which can load provider libraries, hence async. */
  listProviders(): Promise<ProviderInfo[]>;
  readonly version: string;
}
