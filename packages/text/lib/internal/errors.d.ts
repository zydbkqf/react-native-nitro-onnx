/**
 * Every code the native side may raise (design §8.10, P2-gaps §5.4).
 *
 * The C++ half of this contract is `cpp/TextErrors.def`; `tests/error_codes_test.mjs`
 * parses that file and fails when the two sets differ, so a new code must be
 * added to both in the same commit.
 */
export declare const TEXT_ERROR_CODES: readonly ["INVALID_UNICODE_INPUT", "EMPTY_TEXT", "INVALID_INPUT", "NOT_LOADED", "ALREADY_LOADED", "LOAD_IN_PROGRESS", "RUN_IN_PROGRESS", "UNLOAD_IN_FLIGHT", "CONFIG_INVALID", "MODEL_LOAD_FAILED", "MODEL_CONTRACT_MISMATCH", "INPUT_TOO_LONG", "BATCH_TOO_LARGE", "PREFIX_BOUNDARY_UNRESOLVED", "PREFIX_UNSUPPORTED", "TOKENIZER_OFFSET_UNAVAILABLE", "TOKENIZER_ABI_MISMATCH", "UNSUPPORTED_TASK", "FEATURE_UNAVAILABLE", "INFERENCE_FAILED", "ASSET_NOT_FOUND", "ASSET_INTEGRITY_MISMATCH", "ASSET_EXTRACT_FAILED", "COMPONENT_UNAVAILABLE", "LANGUAGE_UNAVAILABLE", "MODEL_SEMANTIC_MISMATCH", "TOKENIZER_LAYOUT_UNSUPPORTED", "LEMMA_NOT_FOUND", "REQUEST_CANCELLED", "MEMORY_LIMIT_EXCEEDED"];
export type TextErrorCode = (typeof TEXT_ERROR_CODES)[number];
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
