// Punctuation edit application (P1 §3.9).
//
// The native side returns edits only; the text is assembled here so both sides
// cannot disagree about the merge rule. Two properties are frozen: edits at the
// same position merge in generation order into one insertion, and positions
// are applied right to left so earlier offsets stay valid.

import type { PunctuationEdit } from "../specs/OnnxText.nitro";

interface GraphemeSegment {
  index: number;
}

interface GraphemeSegmenter {
  segment(input: string): Iterable<GraphemeSegment>;
}

let cachedSegmenter: GraphemeSegmenter | null | undefined;

function graphemeSegmenter(): GraphemeSegmenter | null {
  if (cachedSegmenter !== undefined) return cachedSegmenter;
  if (typeof Intl === "undefined") {
    cachedSegmenter = null;
    return null;
  }
  try {
    const Segmenter = (Intl as unknown as {
      Segmenter?: new (
        locales?: string | string[],
        options?: { granularity: "grapheme" }
      ) => GraphemeSegmenter;
    }).Segmenter;
    cachedSegmenter = Segmenter
      ? new Segmenter(undefined, { granularity: "grapheme" })
      : null;
  } catch {
    cachedSegmenter = null;
  }
  return cachedSegmenter;
}

/** All UTF-16 boundaries when Intl.Segmenter is available; null means fallback. */
function boundarySet(text: string): Set<number> | null {
  const segmenter = graphemeSegmenter();
  if (segmenter == null) return null;
  try {
    const boundaries = new Set<number>();
    for (const segment of segmenter.segment(text)) boundaries.add(segment.index);
    boundaries.add(text.length);
    return boundaries;
  } catch {
    return null;
  }
}

function codePointBefore(text: string, position: number): number {
  const unit = text.charCodeAt(position - 1);
  if (unit >= 0xdc00 && unit <= 0xdfff && position >= 2) {
    const high = text.charCodeAt(position - 2);
    if (high >= 0xd800 && high <= 0xdbff) {
      return (high - 0xd800) * 0x400 + (unit - 0xdc00) + 0x10000;
    }
  }
  return unit;
}

function codePointAt(text: string, position: number): number {
  const unit = text.charCodeAt(position);
  if (unit >= 0xd800 && unit <= 0xdbff && position + 1 < text.length) {
    const low = text.charCodeAt(position + 1);
    if (low >= 0xdc00 && low <= 0xdfff) {
      return (unit - 0xd800) * 0x400 + (low - 0xdc00) + 0x10000;
    }
  }
  return unit;
}

let markPattern: RegExp | null | undefined;
let spacingMarkPattern: RegExp | null | undefined;
let pictographicPattern: RegExp | null | undefined;

function unicodePattern(pattern: string): RegExp | null {
  try {
    return new RegExp(pattern, "u");
  } catch {
    return null;
  }
}

function isMark(codePoint: number): boolean {
  if (markPattern === undefined) markPattern = unicodePattern("\\p{M}");
  if (markPattern != null) return markPattern.test(String.fromCodePoint(codePoint));
  return (
    (codePoint >= 0x0300 && codePoint <= 0x036f) ||
    (codePoint >= 0x1ab0 && codePoint <= 0x1aff) ||
    (codePoint >= 0x1dc0 && codePoint <= 0x1dff) ||
    (codePoint >= 0x20d0 && codePoint <= 0x20ff) ||
    (codePoint >= 0xfe20 && codePoint <= 0xfe2f)
  );
}

function isSpacingMark(codePoint: number): boolean {
  if (spacingMarkPattern === undefined) spacingMarkPattern = unicodePattern("\\p{Mc}");
  return spacingMarkPattern != null && spacingMarkPattern.test(String.fromCodePoint(codePoint));
}

function isExtendedPictographic(codePoint: number): boolean {
  if (pictographicPattern === undefined) {
    pictographicPattern = unicodePattern("\\p{Extended_Pictographic}");
  }
  if (pictographicPattern != null) {
    return pictographicPattern.test(String.fromCodePoint(codePoint));
  }
  return (
    codePoint === 0x00a9 ||
    codePoint === 0x00ae ||
    (codePoint >= 0x203c && codePoint <= 0x3299) ||
    (codePoint >= 0x1f000 && codePoint <= 0x1faff) ||
    (codePoint >= 0x1fc00 && codePoint <= 0x1fffd)
  );
}

function isVariationSelector(codePoint: number): boolean {
  return (
    (codePoint >= 0xfe00 && codePoint <= 0xfe0f) ||
    (codePoint >= 0xe0100 && codePoint <= 0xe01ef)
  );
}

function isRegionalIndicator(codePoint: number): boolean {
  return codePoint >= 0x1f1e6 && codePoint <= 0x1f1ff;
}

function isEmojiModifier(codePoint: number): boolean {
  return codePoint >= 0x1f3fb && codePoint <= 0x1f3ff;
}

function isKeycap(codePoint: number): boolean {
  return codePoint === 0x20e3;
}

function isTag(codePoint: number): boolean {
  return codePoint >= 0xe0020 && codePoint <= 0xe007f;
}

function isPrepend(codePoint: number): boolean {
  return (
    (codePoint >= 0x0600 && codePoint <= 0x0605) ||
    codePoint === 0x06dd ||
    codePoint === 0x070f ||
    (codePoint >= 0x0890 && codePoint <= 0x0891) ||
    codePoint === 0x08e2 ||
    codePoint === 0x0d4e ||
    codePoint === 0x110bd ||
    codePoint === 0x110cd ||
    (codePoint >= 0x111c2 && codePoint <= 0x111c3) ||
    codePoint === 0x1193f ||
    codePoint === 0x11941 ||
    codePoint === 0x11a3a ||
    (codePoint >= 0x11a84 && codePoint <= 0x11a89) ||
    codePoint === 0x11d46 ||
    codePoint === 0x11f02
  );
}

type Hangul = "L" | "V" | "T" | "LV" | "LVT" | null;

function hangulType(codePoint: number): Hangul {
  if ((codePoint >= 0x1100 && codePoint <= 0x115f) || (codePoint >= 0xa960 && codePoint <= 0xa97c)) {
    return "L";
  }
  if ((codePoint >= 0x1160 && codePoint <= 0x11a7) || (codePoint >= 0xd7b0 && codePoint <= 0xd7c6)) {
    return "V";
  }
  if ((codePoint >= 0x11a8 && codePoint <= 0x11ff) || (codePoint >= 0xd7cb && codePoint <= 0xd7fb)) {
    return "T";
  }
  if (codePoint >= 0xac00 && codePoint <= 0xd7a3) {
    return (codePoint - 0xac00) % 28 === 0 ? "LV" : "LVT";
  }
  return null;
}

function hasExtendedPictographicBefore(text: string, position: number): boolean {
  let cursor = position - 1;
  while (cursor > 0) {
    const codePoint = codePointBefore(text, cursor);
    if (isMark(codePoint) || isVariationSelector(codePoint) || isEmojiModifier(codePoint) ||
        codePoint === 0x200d) {
      cursor -= codePoint > 0xffff ? 2 : 1;
      continue;
    }
    return isExtendedPictographic(codePoint);
  }
  return false;
}

/** Conservative UAX #29 fallback for engines without Intl.Segmenter. */
function isFallbackBoundary(text: string, position: number): boolean {
  if (position <= 0 || position >= text.length) return true;

  const previousUnit = text.charCodeAt(position - 1);
  const nextUnit = text.charCodeAt(position);
  if (previousUnit >= 0xd800 && previousUnit <= 0xdbff &&
      nextUnit >= 0xdc00 && nextUnit <= 0xdfff) {
    return false;
  }

  const next = codePointAt(text, position);
  const previous = codePointBefore(text, position);

  if (next === 0x200d) return false;
  if (previous === 0x200d &&
      hasExtendedPictographicBefore(text, position) && isExtendedPictographic(next)) {
    return false;
  }
  if (isMark(next) || isSpacingMark(next) || isVariationSelector(next) ||
      isEmojiModifier(next) || isKeycap(next) || isTag(next)) {
    return false;
  }
  if (isPrepend(previous)) return false;

  if (isRegionalIndicator(previous) && isRegionalIndicator(next)) {
    let count = 0;
    let cursor = position;
    while (cursor > 0) {
      const codePoint = codePointBefore(text, cursor);
      if (!isRegionalIndicator(codePoint)) break;
      ++count;
      cursor -= codePoint > 0xffff ? 2 : 1;
    }
    if (count % 2 === 1) return false;
  }

  const before = hangulType(previous);
  const after = hangulType(next);
  if (before === "L" && (after === "L" || after === "V" || after === "LV" || after === "LVT")) {
    return false;
  }
  if ((before === "LV" || before === "V") && (after === "V" || after === "T")) return false;
  if ((before === "LVT" || before === "T") && after === "T") return false;

  return true;
}

function assertEdits(text: string, edits: readonly PunctuationEdit[]): void {
  if (typeof text !== "string") throw new TypeError("applyPunctuationEdits: text must be a string");
  if (!Array.isArray(edits)) throw new TypeError("applyPunctuationEdits: edits must be an array");

  const boundaries = edits.length > 0 ? boundarySet(text) : null;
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
    const onBoundary = boundaries != null
      ? boundaries.has(edit.position)
      : isFallbackBoundary(text, edit.position);
    if (!onBoundary) {
      throw new TypeError(
        `applyPunctuationEdits: edit.position ${edit.position} is not a grapheme cluster boundary`
      );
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
