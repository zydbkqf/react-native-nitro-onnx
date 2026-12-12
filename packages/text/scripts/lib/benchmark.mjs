// Keeps `benchmarks/seq2seq-gec/README.md` honest against its own results.json.
//
// The benchmark table is a rendering of machine-written numbers, and a rendering
// that is retyped drifts: someone re-runs the screening, updates results.json,
// and the table keeps the old latency. So the table is parsed and compared
// field by field instead of being trusted.
//
// Only the six numeric columns are compared. Prose in the same file is not
// checked — that would be checking a description, not a measurement.

import { readFile } from 'node:fs/promises';
import path from 'node:path';

const COLUMNS = ['bytes', 'ms', 'em', 'clean'];

function cells(line) {
  return line
    .split('|')
    .slice(1, -1)
    .map((cell) => cell.trim());
}

function number(text) {
  return Number(text.replace(/[,_\s]/g, ''));
}

export function parseTable(markdown) {
  const rows = new Map();
  for (const line of markdown.split('\n')) {
    if (!line.startsWith('| `')) continue;
    const parts = cells(line);
    if (parts.length !== 6) continue;
    const id = parts[0].replace(/`/g, '');
    const [emPassed, emTotal] = parts[3].split('/').map(number);
    const [cleanPassed, cleanTotal] = parts[4].split('/').map(number);
    rows.set(id, {
      bytes: number(parts[1]),
      ms: number(parts[2]),
      em: [emPassed, emTotal],
      clean: [cleanPassed, cleanTotal],
    });
  }
  return rows;
}

export function compare(results, rows) {
  const problems = [];
  const seen = new Set();

  for (const run of results.runs) {
    seen.add(run.id);
    const row = rows.get(run.id);
    if (!row) {
      problems.push(`${run.id}: in results.json but not in the table`);
      continue;
    }
    const expected = {
      bytes: run.totalBytes,
      ms: run.latencyMs.best,
      em: [run.em.passed, run.em.total],
      clean: [run.cleanLeftAlone.passed, run.cleanLeftAlone.total],
    };
    for (const column of COLUMNS) {
      const want = expected[column];
      const got = row[column];
      const same = Array.isArray(want)
        ? want[0] === got[0] && want[1] === got[1]
        : want === got;
      // Latency is rounded to one decimal in both places; bytes must match exactly.
      if (!same) {
        problems.push(`${run.id}: ${column} is ${JSON.stringify(got)} in the table, ` +
          `${JSON.stringify(want)} in results.json`);
      }
    }
  }

  for (const id of rows.keys()) {
    if (!seen.has(id)) problems.push(`${id}: in the table but not in results.json`);
  }
  return problems;
}

export async function check(root = process.cwd()) {
  const dir = path.join(root, 'benchmarks', 'seq2seq-gec');
  const results = JSON.parse(await readFile(path.join(dir, 'results.json'), 'utf8'));
  const markdown = await readFile(path.join(dir, 'README.md'), 'utf8');
  return compare(results, parseTable(markdown));
}