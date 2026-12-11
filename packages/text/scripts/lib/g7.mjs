// Structural checks for the G7 probe corpus.
//
// The corpus exists to prove that the spelling side and the n-gram side split
// text the same way before context reranking is ever enabled. Two failures make
// such a corpus worthless, and both are silent:
//
//   - a pair that skips a category, so nothing ever probes hyphens or NBSP;
//   - a case whose text does not actually contain the feature its category
//     names, so the probe passes because there was nothing to disagree on.
//
// So every check below is about coverage rather than about the exact expected
// tokens: the tokens come from the two implementations being compared, and
// freezing them here would just create a second source of truth.

export const PROBE_CORPUS_VERSION = 1;

export const CATEGORIES = [
  "punctuation",
  "contractions",
  "hyphens",
  "acronyms",
  "possessives",
  "unicode-hyphens",
  "case-fullwidth",
  "whitespace",
];

export const TOKENIZATIONS = ["word:en", "word:zh", "char", "jieba-word"];

/** Which tokenizations are meaningful for a language. */
export const MODES_BY_LANGUAGE = {
  en: ["word:en"],
  zh: ["word:zh", "char", "jieba-word"],
};

/**
 * Each category must contain the feature it is named after. Without this a
 * "hyphens" case built from ordinary words passes both sides trivially.
 */
const FEATURE = {
  punctuation: /[,.!?;:…（）()「」“”"']/u,
  contractions: /['’](?:t|s|d|ll|re|ve|m)\b/u,
  hyphens: /-/u,
  acronyms: /(?:[A-Za-z]\.){2,}/u,
  possessives: /['’](?:s\b|\s|$)/u,
  "unicode-hyphens": /[\u2010\u2011\u2013]/u,
  // The category covers both halves of "大小写与全角": a fullwidth letter and a
  // word-internal capital (iPhone, eBay) break uppercase normalisation in
  // different ways, and either one makes the case worth running.
  "case-fullwidth": /[\uFF01-\uFF5E\u3000]|\p{Ll}\p{Lu}/u,
  whitespace: /[\t\u00A0\u3000]| {2}/u,
};

const PAIR_ID = /^[a-z]{2,3}(-[a-z0-9]+)+$/;
const CASE_ID = /^[a-z0-9]+(-[a-z0-9]+)+$/;
const LANGUAGE = /^[a-z]{2,3}$/;

export class ProbeError extends Error {
  constructor(message) {
    super(message);
    this.name = "ProbeError";
  }
}

/**
 * Throws on the first structural violation. Shape problems are better caught
 * one at a time: the second error is usually a consequence of the first.
 * @param {any} corpus
 */
export function assertCorpusSemantics(corpus) {
  if (corpus.probeCorpusVersion !== PROBE_CORPUS_VERSION) {
    throw new ProbeError(
      `probeCorpusVersion ${corpus.probeCorpusVersion} != ${PROBE_CORPUS_VERSION}`,
    );
  }

  const seenPairs = new Set();
  const seenCases = new Set();
  for (const [pairIndex, pair] of corpus.pairs.entries()) {
    const where = `pairs[${pairIndex}]`;
    if (!PAIR_ID.test(pair.id)) {
      throw new ProbeError(`${where}: "${pair.id}" is not a pair id`);
    }
    if (seenPairs.has(pair.id)) {
      throw new ProbeError(`${where}: duplicate pair id "${pair.id}"`);
    }
    seenPairs.add(pair.id);

    if (!LANGUAGE.test(pair.language)) {
      throw new ProbeError(`${where}: "${pair.language}" is not a lowercase ISO 639 code`);
    }
    const modes = MODES_BY_LANGUAGE[pair.language];
    if (!modes) {
      throw new ProbeError(`${where}: no tokenization set is defined for "${pair.language}"`);
    }
    for (const field of ["spelling", "ngram"]) {
      if (!TOKENIZATIONS.includes(pair[field])) {
        throw new ProbeError(`${where}.${field}: "${pair[field]}" is not a tokenization`);
      }
      if (!modes.includes(pair[field])) {
        throw new ProbeError(
          `${where}.${field}: "${pair[field]}" does not apply to ${pair.language} (${modes.join(", ")})`,
        );
      }
    }

    const byCategory = new Map();
    for (const [caseIndex, entry] of pair.cases.entries()) {
      const caseWhere = `${where}.cases[${caseIndex}]`;
      if (!CASE_ID.test(entry.id)) {
        throw new ProbeError(`${caseWhere}: "${entry.id}" is not a case id`);
      }
      if (seenCases.has(entry.id)) {
        throw new ProbeError(`${caseWhere}: duplicate case id "${entry.id}"`);
      }
      seenCases.add(entry.id);
      if (!CATEGORIES.includes(entry.category)) {
        throw new ProbeError(`${caseWhere}: unknown category "${entry.category}"`);
      }
      const feature = FEATURE[entry.category];
      if (!feature.test(entry.text)) {
        throw new ProbeError(
          `${caseWhere}: category "${entry.category}" but the text contains no such feature, so it probes nothing`,
        );
      }
      if (/[\n\r\u0000]/u.test(entry.text)) {
        throw new ProbeError(`${caseWhere}: text must be a single line without control characters`);
      }
      byCategory.set(entry.category, (byCategory.get(entry.category) ?? 0) + 1);
    }

    const missing = CATEGORIES.filter((category) => !byCategory.has(category));
    if (missing.length > 0) {
      throw new ProbeError(`${where}: no case for ${missing.join(", ")}`);
    }
  }
}

/**
 * Coverage report, also used by the CLI summary: which pairs exist and how many
 * cases each category carries.
 * @param {any} corpus
 */
export function coverage(corpus) {
  return corpus.pairs.map((pair) => {
    const counts = {};
    for (const category of CATEGORIES) counts[category] = 0;
    for (const entry of pair.cases) counts[entry.category] += 1;
    return { id: pair.id, language: pair.language, spelling: pair.spelling, ngram: pair.ngram, counts };
  });
}

/**
 * Pairs that should exist but do not. A missing pair cannot fail, so it has to
 * be named rather than merely absent: `char` and `word:zh` get a probe the day
 * a spelling path consumes them, and until then the docs say so.
 * @param {any} corpus
 */
export function missingPairs(corpus) {
  // The key covers both sides. Checking only `ngram` would stay green after
  // someone changed the spelling side of an existing pair, which is exactly the
  // drift this list exists to catch: a pair is a (language, spelling, ngram)
  // triple, and two of them can share a language and an ngram.
  const key = (language, spelling, ngram) => `${language}/${spelling}/${ngram}`;
  const present = new Set(corpus.pairs.map((pair) => key(pair.language, pair.spelling, pair.ngram)));
  const expected = [
    { language: "en", spelling: "word:en", ngram: "word:en" },
    { language: "zh", spelling: "jieba-word", ngram: "jieba-word" },
  ];
  return expected
    .filter((pair) => !present.has(key(pair.language, pair.spelling, pair.ngram)))
    .map((pair) => `${pair.language}/${pair.spelling}/${pair.ngram}`);
}