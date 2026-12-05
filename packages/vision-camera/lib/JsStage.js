import { NitroModules } from "react-native-nitro-modules";
let host;
function stageHost() {
    host ??= NitroModules.createHybridObject("JsStageHost");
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
export function jsStage(fn, options) {
    const stageHandle = stageHost().make((context, done) => {
        let next;
        try {
            next = fn(context);
        }
        catch (error) {
            console.warn("[jsStage] function threw; keeping the frame context:", error);
        }
        done(next ?? context);
    }, options?.timeoutMs);
    return {
        stageHandle,
        release: () => stageHost().drop(stageHandle),
    };
}
