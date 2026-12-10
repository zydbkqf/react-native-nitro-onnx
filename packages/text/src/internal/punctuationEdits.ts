// Punctuation edit application (P1 §3.9).
//
// The native side returns edits only; the text is assembled here so both sides
// cannot disagree about the merge rule. Two properties are frozen: edits at the
// same position merge in generation order into one insertion, and positions
// are applied right to left so earlier offsets stay valid.

import type { PunctuationEdit } from "../specs/OnnxText.nitro";

function assertEdits(text: string, edits: readonly PunctuationEdit[]): void {
  if (typeof text !== "string") throw new TypeError("applyPunctuationEdits: text must be a string");
  if (!Array.isArray(edits)) throw new TypeError("applyPunctuationEdits: edits must be an array");
  for (const edit of edits) {
    if (edit == null || typeof edit !== "object") {
      throw new TypeError("applyPunctuationEdits: every edit must be an object");
    }
    if (typeof edit.text !== "string") throw new TypeError("applyPunctuationEdits: edit.text must be a string");
    if (!Number.isInteger(edit.position)) {
      throw new TypeError("applyPunctuationEdits: edit.position must be an integer");
    }
    if (edit.position < 0 || edit.position > text.length) {
      throw new TypeError(`applyPunctuationEdits: edit.position ${edit.position} is outside [0, ${text.length}]`);
    }
  }
}

/**
 * Applies insertion-only edits. Characters of `text` keep their order and
 * bytes; only punctuation is inserted between them.
 */
export function applyPunctuationEdits(text: string, edits: readonly PunctuationEdit[]): string {
  assertEdits(text, edits);
  if (edits.length === 0) return text;

  const merged = new Map<number, string>();
  for (const edit of edits) {
    merged.set(edit.position, (merged.get(edit.position) ?? "") + edit.text);
  }

  let out = text;
  const positions = Array.from(merged.keys()).sort((a, b) => b - a);
  for (const position of positions) {
    out = out.slice(0, position) + (merged.get(position) as string) + out.slice(position);
  }
  return out;
}
