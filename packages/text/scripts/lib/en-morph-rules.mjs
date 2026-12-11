// Regular English inflection, mirrored by cpp/model/EnMorphRules.cpp.
//
// Two consumers:
//   - scripts/extract-paradigm-en.mjs uses it to decide which dictionary entries
//     are *irregular* (anything the rules cannot produce) so the shipped table
//     stays small;
//   - cpp/tests/paradigm_en_test.cpp compares the two implementations over the
//     shipped table, so the table can never silently outgrow the rules.
//
// The rules are deliberately narrow. They cover the productive patterns and
// nothing else: a verb like "travel" (travelled/traveling) is spelled both ways
// in the data, so it is stored as an entry rather than guessed at.

const VOWELS = new Set(['a', 'e', 'i', 'o', 'u']);

const isConsonant = (ch) => ch != null && /[a-z]/.test(ch) && !VOWELS.has(ch);

/** s/x/z/ch/sh take -es; consonant + y becomes -ies; everything else takes -s. */
export function pluralize(lemma) {
  if (/(s|x|z|ch|sh)$/.test(lemma)) return lemma + 'es';
  if (/[^aeiou]y$/.test(lemma)) return lemma.slice(0, -1) + 'ies';
  return lemma + 's';
}

/** The same shape as the plural, and for the same reason: "goes", "tries". */
export function thirdPerson(lemma) {
  if (/(s|x|z|ch|sh|o)$/.test(lemma)) return lemma + 'es';
  if (/[^aeiou]y$/.test(lemma)) return lemma.slice(0, -1) + 'ies';
  return lemma + 's';
}

/**
 * CVC doubling: "run" -> "running", but not "visit" -> "visitting".
 * Written as "one syllable, one vowel, ends consonant-vowel-consonant" because
 * a real stress test needs a pronunciation dictionary; single-syllable is the
 * subset both spellings agree on. `w`/`x`/`y` never double, and `l`/`s`/`f`/`z`
 * are already long in the spelling ("fall", "pass", "buzz").
 */
function doublesFinal(lemma) {
  if (lemma.length < 3) return false;
  const [c1, v, c2] = [lemma.at(-3), lemma.at(-2), lemma.at(-1)];
  if (!isConsonant(c1) || !VOWELS.has(v) || !isConsonant(c2)) return false;
  if ('wxylsfz'.includes(c2)) return false;
  // Only words with a single vowel letter double: "stop" yes, "repeat" no.
  return [...lemma].filter((ch) => VOWELS.has(ch)).length === 1;
}

export function pastTense(lemma) {
  if (lemma.endsWith('e')) return lemma + 'd';
  if (/[^aeiou]y$/.test(lemma)) return lemma.slice(0, -1) + 'ied';
  if (doublesFinal(lemma)) return lemma + lemma.at(-1) + 'ed';
  return lemma + 'ed';
}

export function presentParticiple(lemma) {
  if (lemma.endsWith('ie')) return lemma.slice(0, -2) + 'ying';
  // "see" keeps the e ("seeing"), "make" drops it, but a stem ending in "ye"
  // keeps it so that "dye" is "dyeing" and not the unrelated "dying".
  if (lemma.endsWith('ye')) return lemma + 'ing';
  if (lemma.endsWith('e') && !lemma.endsWith('ee')) return lemma.slice(0, -1) + 'ing';
  if (doublesFinal(lemma)) return lemma + lemma.at(-1) + 'ing';
  return lemma + 'ing';
}

export function comparative(lemma) {
  if (lemma.endsWith('e')) return lemma + 'r';
  if (/[^aeiou]y$/.test(lemma)) return lemma.slice(0, -1) + 'ier';
  if (doublesFinal(lemma)) return lemma + lemma.at(-1) + 'er';
  return lemma + 'er';
}

export function superlative(lemma) {
  if (lemma.endsWith('e')) return lemma + 'st';
  if (/[^aeiou]y$/.test(lemma)) return lemma.slice(0, -1) + 'iest';
  if (doublesFinal(lemma)) return lemma + lemma.at(-1) + 'est';
  return lemma + 'est';
}