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

function isZwnjOrZwj(codePoint: number): boolean {
  return codePoint === 0x200c || codePoint === 0x200d;
}

function isGraphemeExtend(codePoint: number): boolean {
  return (
    (isMark(codePoint) && !isSpacingMark(codePoint)) ||
    isVariationSelector(codePoint) ||
    isEmojiModifier(codePoint) ||
    isZwnjOrZwj(codePoint) ||
    isTag(codePoint) ||
    codePoint === 0xff9e ||
    codePoint === 0xff9f
  );
}

// Unicode 17.0.0 GraphemeBreakProperty.txt, GCB=Control. CR/LF are handled
// separately by GB3/GB4/GB5 and are intentionally absent here.
const CONTROL_RANGES: readonly (readonly [number, number])[] = [
  [0x0000, 0x0009],
  [0x000b, 0x000c],
  [0x000e, 0x001f],
  [0x007f, 0x009f],
  [0x00ad, 0x00ad],
  [0x061c, 0x061c],
  [0x180e, 0x180e],
  [0x200b, 0x200b],
  [0x200e, 0x200f],
  [0x2028, 0x2029],
  [0x202a, 0x202e],
  [0x2060, 0x206f],
  [0xfeff, 0xfeff],
  [0xfff0, 0xfffb],
  [0x13430, 0x1343f],
  [0x1bca0, 0x1bca3],
  [0x1d173, 0x1d17a],
  [0xe0000, 0xe001f],
  [0xe0080, 0xe00ff],
  [0xe01f0, 0xe0fff]
];

function inRanges(codePoint: number, ranges: readonly (readonly [number, number])[]): boolean {
  for (const [start, end] of ranges) {
    if (codePoint < start) return false;
    if (codePoint <= end) return true;
  }
  return false;
}

/** UAX #29 Control, including CR/LF separately handled by the caller. */
function isControl(codePoint: number): boolean {
  return inRanges(codePoint, CONTROL_RANGES);
}

// Unicode 17.0.0 DerivedCoreProperties.txt, InCB=Consonant. This covers the
// scripts that Unicode assigns InCB=Consonant; other Indic scripts fall
// through to the normal grapheme rules.
const INCB_CONSONANT_RANGES: readonly (readonly [number, number])[] = [
  [0x0915, 0x0939],
  [0x0958, 0x095f],
  [0x0978, 0x097f],
  [0x0995, 0x09a8],
  [0x09aa, 0x09b0],
  [0x09b2, 0x09b2],
  [0x09b6, 0x09b9],
  [0x09dc, 0x09dd],
  [0x09df, 0x09df],
  [0x09f0, 0x09f1],
  [0x0a95, 0x0aa8],
  [0x0aaa, 0x0ab0],
  [0x0ab2, 0x0ab3],
  [0x0ab5, 0x0ab9],
  [0x0af9, 0x0af9],
  [0x0b15, 0x0b28],
  [0x0b2a, 0x0b30],
  [0x0b32, 0x0b33],
  [0x0b35, 0x0b39],
  [0x0b5c, 0x0b5d],
  [0x0b5f, 0x0b5f],
  [0x0b71, 0x0b71],
  [0x0c15, 0x0c28],
  [0x0c2a, 0x0c39],
  [0x0c58, 0x0c5a],
  [0x0d15, 0x0d3a],
  [0x1000, 0x102a],
  [0x103f, 0x103f],
  [0x1050, 0x1055],
  [0x105a, 0x105d],
  [0x1061, 0x1061],
  [0x1065, 0x1066],
  [0x106e, 0x1070],
  [0x1075, 0x1081],
  [0x108e, 0x108e],
  [0x1780, 0x17b3],
  [0x1a20, 0x1a54],
  [0x1b0b, 0x1b0c],
  [0x1b13, 0x1b33],
  [0x1b45, 0x1b4c],
  [0x1b83, 0x1ba0],
  [0x1bae, 0x1baf],
  [0x1bbb, 0x1bbd],
  [0xa989, 0xa98b],
  [0xa98f, 0xa9b2],
  [0xa9e0, 0xa9e4],
  [0xa9e7, 0xa9ef],
  [0xa9fa, 0xa9fe],
  [0xaa60, 0xaa6f],
  [0xaa71, 0xaa73],
  [0xaa7a, 0xaa7a],
  [0xaa7e, 0xaa7f],
  [0xaae0, 0xaaea],
  [0xabc0, 0xabda],
  [0x10a00, 0x10a00],
  [0x10a10, 0x10a13],
  [0x10a15, 0x10a17],
  [0x10a19, 0x10a35],
  [0x11103, 0x11126],
  [0x11144, 0x11144],
  [0x11147, 0x11147],
  [0x11380, 0x11389],
  [0x1138b, 0x1138b],
  [0x1138e, 0x1138e],
  [0x11390, 0x113b5],
  [0x11900, 0x11906],
  [0x11909, 0x11909],
  [0x1190c, 0x11913],
  [0x11915, 0x11916],
  [0x11918, 0x1192f],
  [0x11a00, 0x11a00],
  [0x11a0b, 0x11a32],
  [0x11a50, 0x11a50],
  [0x11a5c, 0x11a83],
  [0x11f04, 0x11f10],
  [0x11f12, 0x11f33]
];

function isInCBConsonant(codePoint: number): boolean {
  return inRanges(codePoint, INCB_CONSONANT_RANGES);
}

function isInCBLinker(codePoint: number): boolean {
  return (
    codePoint === 0x094d ||
    codePoint === 0x09cd ||
    codePoint === 0x0acd ||
    codePoint === 0x0b4d ||
    codePoint === 0x0c4d ||
    codePoint === 0x0d4d ||
    codePoint === 0x1039 ||
    codePoint === 0x17d2 ||
    codePoint === 0x1a60 ||
    codePoint === 0x1b44 ||
    codePoint === 0x1bab ||
    codePoint === 0xa9c0 ||
    codePoint === 0xaaf6 ||
    codePoint === 0x10a3f ||
    codePoint === 0x11133 ||
    codePoint === 0x113d0 ||
    codePoint === 0x1193e ||
    codePoint === 0x11a47 ||
    codePoint === 0x11a99 ||
    codePoint === 0x11f42
  );
}

function isInCBExtend(codePoint: number): boolean {
  // Conservative superset of InCB=Extend: all marks plus the non-mark
  // extenders that Unicode assigns to Indic conjunct sequences.
  return (
    isMark(codePoint) ||
    isVariationSelector(codePoint) ||
    isEmojiModifier(codePoint) ||
    isZwnjOrZwj(codePoint) ||
    isTag(codePoint) ||
    codePoint === 0xff9e ||
    codePoint === 0xff9f
  );
}

function hasIndicConjunctBefore(text: string, position: number): boolean {
  let cursor = position;
  let sawLinker = false;
  while (cursor > 0) {
    const codePoint = codePointBefore(text, cursor);
    if (isInCBLinker(codePoint)) {
      sawLinker = true;
    } else if (!isInCBExtend(codePoint)) {
      return sawLinker && isInCBConsonant(codePoint);
    }
    cursor -= codePoint > 0xffff ? 2 : 1;
  }
  return false;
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
    if (codePoint !== 0x200d && isGraphemeExtend(codePoint)) {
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

  // GB3/GB4/GB5: CRLF is one cluster; controls always break on both sides.
  if (previous === 0x000d && next === 0x000a) return false;
  if (isControl(previous) || previous === 0x000d || previous === 0x000a) return true;
  if (isControl(next) || next === 0x000d || next === 0x000a) return true;

  if (isGraphemeExtend(next) || isSpacingMark(next) || isKeycap(next)) {
    return false;
  }
  if (isPrepend(previous)) return false;

  if (isInCBConsonant(next) && hasIndicConjunctBefore(text, position)) return false;

  if (previous === 0x200d &&
      hasExtendedPictographicBefore(text, position) && isExtendedPictographic(next)) {
    return false;
  }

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
