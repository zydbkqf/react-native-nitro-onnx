import assert from 'node:assert/strict';
import { test } from 'node:test';

import { check, compare, parseTable } from '../scripts/lib/benchmark.mjs';

test('the committed benchmark table matches results.json', async () => {
  const problems = await check();
  assert.deepEqual(problems, [], problems.join('\n'));
});

test('a retyped number is caught', () => {
  const results = {
    runs: [{
      id: 'x', totalBytes: 100, latencyMs: { best: 1.5 },
      em: { passed: 2, total: 3 }, cleanLeftAlone: { passed: 1, total: 2 },
    }],
  };
  const row = '| `x` | 100 | 1.5 | 2/3 | 1/2 | — |';
  assert.deepEqual(compare(results, parseTable(row)), []);

  const drifted = parseTable('| `x` | 100 | 2.5 | 2/3 | 1/2 | — |');
  assert.match(compare(results, drifted).join('\n'), /ms is 2\.5 in the table, 1\.5 in results\.json/);
});

test('a row dropped from the table or added to it is caught', () => {
  const results = {
    runs: [{
      id: 'x', totalBytes: 100, latencyMs: { best: 1.5 },
      em: { passed: 2, total: 3 }, cleanLeftAlone: { passed: 1, total: 2 },
    }],
  };
  assert.match(compare(results, parseTable('')).join('\n'), /in results\.json but not in the table/);
  assert.match(
    compare(results, parseTable('| `x` | 100 | 1.5 | 2/3 | 1/2 | — |\n| `y` | 1 | 1 | 1/1 | 1/1 | — |'))
      .join('\n'),
    /y: in the table but not in results\.json/,
  );
});

test('bytes are compared exactly, not by magnitude', () => {
  const results = {
    runs: [{
      id: 'x', totalBytes: 940, latencyMs: { best: 1 },
      em: { passed: 1, total: 1 }, cleanLeftAlone: { passed: 1, total: 1 },
    }],
  };
  const row = parseTable('| `x` | 941 | 1 | 1/1 | 1/1 | — |');
  assert.match(compare(results, row).join('\n'), /bytes is 941/);
});