// Structural rules for assets/paradigm-en.json.
//
// Shared by the binary generator (refuses to pack a broken table) and by
// `scripts/check-paradigm-en.mjs` (CI). The rule-based redundancy check matters
// most: a slot that only repeats what lib/en-morph-rules.mjs already produces
// would ship a second, silently diverging copy of the same answer.
import {
  comparative,
  pastTense,
  pluralize,
  presentParticiple,
  superlative,
  thirdPerson,
} from './en-morph-rules.mjs';

const POS_SLOTS = {
  N: ['Plural'],
  V: ['Past', 'PastPart', 'PresPart', 'ThirdSg'],
  A: ['Cmp', 'Sup'],
};

const REGULAR = {
  Plural: (lemma) => pluralize(lemma),
  Past: (lemma) => pastTense(lemma),
  PastPart: (lemma) => pastTense(lemma),
  PresPart: (lemma) => presentParticiple(lemma),
  ThirdSg: (lemma) => thirdPerson(lemma),
  Cmp: (lemma) => comparative(lemma),
  Sup: (lemma) => superlative(lemma),
};

export function checkParadigmTable(table) {
  const problems = [];
  if (table?.version !== 1) problems.push('version must be 1');
  const entries = table?.entries;
  if (!Array.isArray(entries) || entries.length === 0) {
    problems.push('entries must be a non-empty array');
    return problems;
  }

  let previous = null;
  const seen = new Set();
  for (const entry of entries) {
    const where = `${entry?.lemma ?? '?'}/${entry?.pos ?? '?'}`;
    if (typeof entry?.lemma !== 'string' || !/^[a-z][a-z-]*$/.test(entry.lemma)) {
      problems.push(`${where}: lemma must be lowercase ASCII letters (hyphen allowed)`);
    }
    const allowed = POS_SLOTS[entry?.pos];
    if (allowed == null) {
      problems.push(`${where}: pos must be one of ${Object.keys(POS_SLOTS).join(', ')}`);
      continue;
    }

    const key = `${entry.lemma}\u0000${entry.pos}`;
    if (seen.has(key)) problems.push(`${where}: duplicate lemma/pos`);
    seen.add(key);
    // The C++ loader binary-searches this table; sortedness is a format
    // requirement, not a tidiness preference.
    if (previous != null) {
      const order = previous.lemma === entry.lemma
        ? previous.pos.localeCompare(entry.pos)
        : previous.lemma < entry.lemma ? -1 : 1;
      if (order > 0) problems.push(`${where}: out of order after ${previous.lemma}/${previous.pos}`);
    }
    previous = entry;

    const slots = Object.keys(entry.forms ?? {});
    if (slots.length === 0) problems.push(`${where}: an entry with no forms is not an exception`);
    for (const slot of slots) {
      if (!allowed.includes(slot)) {
        problems.push(`${where}: slot ${slot} does not exist for pos ${entry.pos}`);
        continue;
      }
      const forms = entry.forms[slot];
      if (!Array.isArray(forms) || forms.length === 0) {
        problems.push(`${where}.${slot}: must be a non-empty array`);
        continue;
      }
      const predicted = REGULAR[slot](entry.lemma);
      for (const form of forms) {
        if (typeof form !== 'string' || form.length === 0) problems.push(`${where}.${slot}: form must be a string`);
        else if (form === predicted) problems.push(`${where}.${slot}: "${form}" is what the rules already produce`);
      }
      if (new Set(forms).size !== forms.length) problems.push(`${where}.${slot}: duplicate form`);
      // Order is the shipped order: generate() returns forms in table order, so
      // an accidental reshuffle would change output without changing data.
      const sorted = [...forms].sort();
      if (forms.join('\u0000') !== sorted.join('\u0000')) {
        problems.push(`${where}.${slot}: forms must be sorted (${forms.join(', ')})`);
      }
    }
  }
  return problems;
}