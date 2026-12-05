import type { HybridObject } from "react-native-nitro-modules";
import type { AnyMap } from "./VisionCamera.nitro";
/**
 * Turns a JS function into a pipeline stage.
 *
 * The function is a `PipelineEntry` with the handle `make()` returned: the
 * native runner calls it between the stages around it, and the map it passes to
 * `done` becomes the context the remaining stages read. Returning the map through
 * `done` instead of a return value is a Nitro constraint, not a design choice:
 * only a `void` JS function is safe to invoke from the pipeline thread, because
 * Nitro wraps it in an async callback that hops to the JS thread. A function with
 * a return value is bound to the JS thread and would be called illegally here.
 *
 * The call blocks the frame for at most `timeoutMs`. JS is not scheduled in
 * parallel with the native stages, so a slow function delays the rest of that
 * frame instead of piling up frames behind it.
 */
export interface JsStageHost extends HybridObject<{
    ios: "c++";
    android: "c++";
}> {
    /**
     * Register the function and return the handle to put in a pipeline.
     *
     * `timeoutMs` bounds how long one frame waits for `done`; 0 or omitted uses
     * the native default (100 ms). A function that never calls `done` fails the
     * frame with `Timeout` instead of stalling it forever.
     */
    make(fn: (context: AnyMap, done: (next: AnyMap) => void) => void, timeoutMs?: number): number;
    /** Forget the handle. A pipeline already assembled keeps the function alive;
     * the handle no longer resolves, like `releaseStage` for native stages. */
    drop(handle: number): void;
    /** Handles that still resolve. For tests and for a leak check. */
    liveCount(): number;
}
