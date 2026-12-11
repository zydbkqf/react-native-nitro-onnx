// Packs assets/paradigm-en.json into the binary the inflector reads.
//
// The JSON stays the source of truth: it is reviewable in a diff, and the binary
// is a deterministic function of it. `--check` recomputes and compares, so CI
// fails when one was edited without the other.
//
//   node scripts/gen-paradigm-en.mjs           # write dict/en/paradigm.bin
//   node scripts/gen-paradigm-en.mjs --check   # verify the committed bytes
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

import { checkParadigmTable } from './lib/check-paradigm.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));
const JSON_PATH = resolve(HERE, '..', 'assets', 'paradigm-en.json');
const BIN_PATH = resolve(HERE, '..', 'dict', 'en', 'paradigm.bin');

const MAGIC = Buffer.from('NPD1', 'ascii');
/** Slot ids are part of the format: C++ has the same table in ParadigmTable.cpp. */
const POS = { N: 0, V: 1, A: 2 };
const SLOT = {
  N: { Plural: 0 },
  V: { Past: 0, PastPart: 1, PresPart: 2, ThirdSg: 3 },
  A: { Cmp: 0, Sup: 1 },
};

function encode(table) {
  const pool = [];
  const poolIndex = new Map();
  const intern = (text) => {
    if (poolIndex.has(text)) return poolIndex.get(text);
    const offset = pool.reduce((sum, item) => sum + item.length, 0);
    pool.push(Buffer.from(text, 'utf8'));
    poolIndex.set(text, offset);
    return offset;
  };
  const lengthOf = (text) => Buffer.byteLength(text, 'utf8');

  // Entries first reference the pool, so intern everything before laying out.
  const prepared = table.entries.map((entry) => {
    const slots = Object.entries(entry.forms).map(([slot, forms]) => ({
      slot: SLOT[entry.pos][slot],
      forms: forms.map((form) => ({ offset: intern(form), length: lengthOf(form) })),
    }));
    slots.sort((a, b) => a.slot - b.slot);
    return {
      lemma: entry.lemma,
      lemmaOffset: intern(entry.lemma),
      lemmaLength: lengthOf(entry.lemma),
      pos: POS[entry.pos],
      slots,
    };
  });

  const poolBytes = Buffer.concat(pool);
  const header = Buffer.alloc(MAGIC.length + 8);
  MAGIC.copy(header, 0);
  header.writeUInt32LE(table.entries.length, MAGIC.length);
  header.writeUInt32LE(poolBytes.length, MAGIC.length + 4);

  const body = [];
  for (const entry of prepared) {
    const fixed = Buffer.alloc(8);
    fixed.writeUInt32LE(entry.lemmaOffset, 0);
    fixed.writeUInt16LE(entry.lemmaLength, 4);
    fixed.writeUInt8(entry.pos, 6);
    fixed.writeUInt8(entry.slots.length, 7);
    body.push(fixed);
    for (const slot of entry.slots) {
      const head = Buffer.alloc(2);
      head.writeUInt8(slot.slot, 0);
      head.writeUInt8(slot.forms.length, 1);
      body.push(head);
      for (const form of slot.forms) {
        const ref = Buffer.alloc(6);
        ref.writeUInt32LE(form.offset, 0);
        ref.writeUInt16LE(form.length, 4);
        body.push(ref);
      }
    }
  }

  return Buffer.concat([header, poolBytes, ...body]);
}

function main() {
  const table = JSON.parse(readFileSync(JSON_PATH, 'utf8'));
  const problems = checkParadigmTable(table);
  if (problems.length > 0) {
    console.error('paradigm table is invalid:');
    for (const problem of problems) console.error('  ' + problem);
    process.exit(1);
  }

  const bytes = encode(table);
  if (process.argv.includes('--check')) {
    let existing;
    try {
      existing = readFileSync(BIN_PATH);
    } catch {
      console.error(`missing ${BIN_PATH}; run node scripts/gen-paradigm-en.mjs`);
      process.exit(1);
    }
    if (!existing.equals(bytes)) {
      console.error('dict/en/paradigm.bin does not match assets/paradigm-en.json');
      process.exit(1);
    }
    console.log(`check:paradigm-en: ${table.entries.length} entries, ${bytes.length} bytes`);
    return;
  }

  mkdirSync(dirname(BIN_PATH), { recursive: true });
  writeFileSync(BIN_PATH, bytes);
  console.log(`wrote ${BIN_PATH} (${table.entries.length} entries, ${bytes.length} bytes)`);
}

main();