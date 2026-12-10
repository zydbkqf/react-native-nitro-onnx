/** Every code the native side may raise (design §8.10). */
export type TextErrorCode = "INVALID_UNICODE_INPUT" | "EMPTY_TEXT" | "INVALID_INPUT" | "NOT_LOADED" | "ALREADY_LOADED" | "LOAD_IN_PROGRESS" | "RUN_IN_PROGRESS" | "UNLOAD_IN_FLIGHT" | "CONFIG_INVALID" | "MODEL_LOAD_FAILED" | "MODEL_CONTRACT_MISMATCH" | "INPUT_TOO_LONG" | "BATCH_TOO_LARGE" | "PREFIX_BOUNDARY_UNRESOLVED" | "PREFIX_UNSUPPORTED" | "TOKENIZER_OFFSET_UNAVAILABLE" | "TOKENIZER_ABI_MISMATCH" | "UNSUPPORTED_TASK" | "FEATURE_UNAVAILABLE" | "INFERENCE_FAILED";
/** Thrown for every failure this package raises. `code` is the contract. */
export declare class TextError extends Error {
    readonly code: TextErrorCode;
    /** Index of the offending sample, when the native side reports one. */
    readonly index?: number;
    constructor(code: TextErrorCode, message: string, index?: number);
}
/**
 * Turns a native rejection into a TextError.
 *
 * Anything that does not carry a known prefix is rethrown untouched: a
 * TypeError from a wrong argument shape, for instance, must reach the caller
 * as-is rather than become INVALID_INPUT (design §8.10.1).
 */
export declare function toTextError(error: unknown): unknown;
