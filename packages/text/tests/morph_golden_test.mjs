// The committed fixture is an input to a C++ test, so a hand edit that makes the
// C++ pass proves nothing. This regenerates it in memory and compares.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { dirname, resolve } from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';

import {
  comparative,
  pastTense,
  pluralize,
  presentParticiple,
  superlative,
  thirdPerson,
} from '../scripts/lib/en-morph-rules.mjs';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const RULES = { pluralize, thirdPerson, pastTense, presentParticiple, comparative, superlative };

test('the committed fixture matches the rules that produced it', () => {
  const document = JSON.parse(readFileSync(resolve(ROOT, 'tests/fixtures/morph-golden-en.json'), 'utf8'));
  assert.equal(document.version, 1);
  assert.ok(document.cases.length >= 50);
  for (const item of document.cases) {
    assert.ok(item.fn in RULES, `unknown rule ${item.fn}`);
    assert.equal(RULES[item.fn](item.lemma), item.expected, `${item.fn}(${item.lemma})`);
  }
});

test('--check agrees with the committed file', () => {
  const output = execFileSync(process.execPath, [resolve(ROOT, 'scripts/gen-morph-golden.mjs'), '--check'], {
    encoding: 'utf8',
  });
  assert.match(output, /check:morph-golden: \d+ cases/);
});

test('the fixture keeps the rule failures the table is there to fix', () => {
  // If these ever start passing as English, someone "fixed" the rules and the
  // split between rules and data has moved - which needs a decision, not a diff.
  const document = JSON.parse(readFileSync(resolve(ROOT, 'tests/fixtures/morph-golden-en.json'), 'utf8'));
  const byKey = new Map(document.cases.map((item) => [`${item.fn}:${item.lemma}`, item.expected]));
  assert.equal(byKey.get('pluralize:quiz'), 'quizes');
  assert.equal(byKey.get('pluralize:hero'), 'heros');
  assert.equal(byKey.get('pastTense:prefer'), 'prefered');
});