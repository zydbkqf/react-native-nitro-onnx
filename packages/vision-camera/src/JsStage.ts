import { NitroModules } from "react-native-nitro-modules";

import type { JsStageHost } from "./specs/JsStageHost.nitro.js";
import type { AnyMap } from "./specs/VisionCamera.nitro.js";

export interface JsStageOptions {
  /**
   * How long one frame may wait for the function. Omitted or 0 uses the native
   * default (100 ms); the function never runs in parallel with the native stages,
   * so this is the frame's own budget, not a queue length.
   */
  timeoutMs?: number;
}

export interface JsStage {
  /** Put this in a `pipeline` entry. */
  stageHandle: number;
  /** Forget the handle. Pipelines already installed keep running. */
  release(): void;
}

let host: JsStageHost | undefined;

function stageHost(): JsStageHost {
  host ??= NitroModules.createHybridObject<JsStageHost>("JsStageHost");
  return host;
}

/**
 * Wraps a JS function as a pipeline stage.
 *
 * The pipeline runs native stages -> this function -> the native stages after
 * it. The function receives a copy of the frame's context map and returns the
 * map the remaining stages read; returning the same object is fine, and
 * `undefined` keeps the existing context.
 *
 * Two consequences of running inside the frame, both deliberate:
 * - it blocks that frame until it returns or `timeoutMs` expires, so the native
 *   stages after it inherit its latency; frames that arrive meanwhile are dropped
 *   by the camera's own policy, never queued here.
 * - it sees context values only. The image is not exposed, so `ImageProxy` /
 *   `PixelBuffer` lifetimes never reach JS.
 *
 * A throwing function is logged and leaves the context unchanged, so one bug does
 * not fail every following frame.
 */
export function jsStage(
  fn: (context: AnyMap) => AnyMap | undefined,
  options?: JsStageOptions,
): JsStage {
  const stageHandle = stageHost().make((context, done) => {
    let next: AnyMap | undefined;
    try {
      next = fn(context);
    } catch (error) {
      console.warn("[jsStage] function threw; keeping the frame context:", error);
    }
    done(next ?? context);
  }, options?.timeoutMs);

  return {
    stageHandle,
    release: () => stageHost().drop(stageHandle),
  };
}
