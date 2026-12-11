// Guards the English irregular table and the binary the runtime reads.
//
// Two independent claims are checked here:
//   1. the JSON table obeys the format contract (checkParadigmTable);
//   2. the packed bytes decode back to exactly that table, so a reader written
//      from the format description — not from the encoder — sees the same data.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';

import { checkParadigmTable } from '../scripts/lib/check-paradigm.mjs';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const table = JSON.parse(readFileSync(resolve(ROOT, 'assets/paradigm-en.json'), 'utf8'));
const bin = readFileSync(resolve(ROOT, 'dict/en/paradigm.bin'));

const POS_BY_ID = ['N', 'V', 'A'];
const SLOT_BY_ID = { N: ['Plural'], V: ['Past', 'PastPart', 'PresPart', 'ThirdSg'], A: ['Cmp', 'Sup'] };

/** Decodes the format as documented in scripts/gen-paradigm-en.mjs. */
function decode(bytes) {
  assert.equal(bytes.subarray(0, 4).toString('ascii'), 'NPD1', 'magic');
  const entryCount = bytes.readUInt32LE(4);
  const poolSize = bytes.readUInt32LE(8);
  const poolStart = 12;
  const pool = bytes.subarray(poolStart, poolStart + poolSize);
  const read = (offset, length) => pool.subarray(offset, offset + length).toString('utf8');

  let cursor = poolStart + poolSize;
  const entries = [];
  for (let i = 0; i < entryCount; i += 1) {
    const lemmaOffset = bytes.readUInt32LE(cursor);
    const lemmaLength = bytes.readUInt16LE(cursor + 4);
    const pos = POS_BY_ID[bytes.readUInt8(cursor + 6)];
    const slotCount = bytes.readUInt8(cursor + 7);
    cursor += 8;
    const forms = {};
    for (let s = 0; s < slotCount; s += 1) {
      const slotId = bytes.readUInt8(cursor);
      const formCount = bytes.readUInt8(cursor + 1);
      cursor += 2;
      const slot = SLOT_BY_ID[pos][slotId];
      forms[slot] = [];
      for (let f = 0; f < formCount; f += 1) {
        const offset = bytes.readUInt32LE(cursor);
        const length = bytes.readUInt16LE(cursor + 4);
        cursor += 6;
        forms[slot].push(read(offset, length));
      }
    }
    entries.push({ lemma: read(lemmaOffset, lemmaLength), pos, forms });
  }
  assert.equal(cursor, bytes.length, 'the file must have no trailing bytes');
  return entries;
}

test('the shipped table passes its own contract', () => {
  assert.deepEqual(checkParadigmTable(table), []);
});

test('the packed binary decodes back to the JSON table', () => {
  assert.deepEqual(decode(bin), table.entries);
});

test('the binary is small enough to justify shipping it', () => {
  // A table that quietly grew into a dictionary would need a different design
  // review (compression, chunking), not a silent 10x in the npm tarball.
  assert.ok(bin.length < 32 * 1024, `${bin.length} bytes`);
});

test('golden paradigms stay correct', () => {
  const byKey = new Map(table.entries.map((entry) => [`${entry.lemma}/${entry.pos}`, entry.forms]));
  assert.deepEqual(byKey.get('go/V'), { Past: ['went'], PastPart: ['gone'] });
  assert.deepEqual(byKey.get('be/V'), { Past: ['was', 'were'], PastPart: ['been'], PresPart: ['being'], ThirdSg: ['is'] });
  assert.deepEqual(byKey.get('mouse/N'), { Plural: ['mice'] });
  assert.deepEqual(byKey.get('good/A'), { Cmp: ['better'], Sup: ['best'] });
  // "dice" and "fish" are both plural and uninflected; storing the identity form
  // is the point, so an "empty means regular" shortcut must not creep in.
  assert.deepEqual(byKey.get('sheep/N'), { Plural: ['sheep'] });
});

test('the contract catches a redundant slot', () => {
  const broken = structuredClone(table);
  broken.entries.push({ lemma: 'walk', pos: 'V', forms: { Past: ['walked'] } });
  assert.match(checkParadigmTable(broken).join('\n'), /already produce/);
});

test('the contract catches unsorted entries and slots', () => {
  const unsortedEntries = structuredClone(table);
  unsortedEntries.entries.reverse();
  assert.match(checkParadigmTable(unsortedEntries).join('\n'), /out of order/);

  const unsortedForms = structuredClone(table);
  const far = unsortedForms.entries.find((entry) => entry.lemma === 'far');
  far.forms.Cmp = ['further', 'farther'];
  assert.match(checkParadigmTable(unsortedForms).join('\n'), /must be sorted/);
});

test('the contract catches a slot that does not exist for its pos', () => {
  const broken = structuredClone(table);
  broken.entries.push({ lemma: 'apple', pos: 'N', forms: { Past: ['appled'] } });
  assert.match(checkParadigmTable(broken).join('\n'), /does not exist for pos N/);
});

test('the contract catches duplicate lemmas and empty form lists', () => {
  const duplicate = structuredClone(table);
  duplicate.entries.push({ lemma: 'go', pos: 'V', forms: { Past: ['goed'] } });
  assert.match(checkParadigmTable(duplicate).join('\n'), /duplicate lemma\/pos/);

  const empty = structuredClone(table);
  empty.entries.push({ lemma: 'zebra', pos: 'N', forms: { Plural: [] } });
  assert.match(checkParadigmTable(empty).join('\n'), /non-empty array/);
});

test('the decoder rejects a truncated file', () => {
  assert.throws(() => decode(bin.subarray(0, bin.length - 2)));
});