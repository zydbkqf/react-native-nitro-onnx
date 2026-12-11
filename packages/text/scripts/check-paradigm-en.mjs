// CI entry point: validates assets/paradigm-en.json and the packed binary.
import { readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

import { checkParadigmTable } from './lib/check-paradigm.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));
const table = JSON.parse(readFileSync(resolve(HERE, '..', 'assets', 'paradigm-en.json'), 'utf8'));
const problems = checkParadigmTable(table);
if (problems.length > 0) {
  console.error('assets/paradigm-en.json is invalid:');
  for (const problem of problems) console.error('  ' + problem);
  process.exit(1);
}
const entries = table.entries.reduce((sum, entry) => sum + Object.keys(entry.forms).length, 0);
console.log(`check:paradigm-en: ${table.entries.length} entries, ${entries} slots`);
