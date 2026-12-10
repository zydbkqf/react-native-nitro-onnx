import type { PunctuationEdit } from "../specs/OnnxText.nitro";
/**
 * Applies insertion-only edits. Characters of `text` keep their order and
 * bytes; only punctuation is inserted between them.
 */
export declare function applyPunctuationEdits(text: string, edits: readonly PunctuationEdit[]): string;
