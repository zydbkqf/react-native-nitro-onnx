import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { test } from 'node:test';

import { check, PACKAGE_ROOT, validate } from '../scripts/lib/gec-baseline.mjs';

const load = async () => {
  const config = JSON.parse(await readFile(path.join(PACKAGE_ROOT, 'assets', 'gec-eval-config.json'), 'utf8'));
  const evalSetText = await readFile(path.join(PACKAGE_ROOT, config.evalSet.path), 'utf8');
  const shippedBaselineText = await readFile(path.join(PACKAGE_ROOT, 'assets', 'gec-baseline.json'), 'utf8');
  return { config, evalSetText, shippedBaselineText, baseline: JSON.parse(shippedBaselineText) };
};

test('the shipped baseline agrees with its config and eval set', async () => {
  assert.deepEqual(await check(), []);
});

test('a retyped metric is caught through the eval set digest, not the number', async () => {
  const fixture = await load();
  const edited = fixture.evalSetText.replace('She goes to school every day .', 'She go to school every day .');
  const problems = validate({ ...fixture, evalSetText: edited });
  assert.match(problems.join('\n'), /config evalSet\.sha256 is .*, the file is/);
});

test('mixing the over-correction units is caught', async () => {
  const fixture = await load();
  const broken = structuredClone(fixture.baseline);
  broken.metrics.overCorrection.threshold = { relative: 1.02 };
  const problems = validate({ ...fixture, baseline: broken });
  assert.match(problems.join('\n'), /overCorrection\.threshold must be absolutePp/);
});

test('an opaque provider name is caught', async () => {
  const fixture = await load();
  const broken = structuredClone(fixture.baseline);
  delete broken.runtime.executionProvider;
  assert.match(validate({ ...fixture, baseline: broken }).join('\n'), /executionProvider is required/);
});

test('a sample account that does not add up is caught', async () => {
  const fixture = await load();
  const broken = structuredClone(fixture.baseline);
  broken.sampleAccount.evaluated -= 1;
  assert.match(validate({ ...fixture, baseline: broken }).join('\n'), /sample account does not add up/);
});

test('an unpinned GLEU implementation is caught', async () => {
  const fixture = await load();
  const broken = structuredClone(fixture.baseline);
  broken.evalTool.version = 'latest';
  assert.match(validate({ ...fixture, baseline: broken }).join('\n'), /evalTool\.version must be a pinned version/);
});

test('an unstable run is not a baseline', async () => {
  const fixture = await load();
  const broken = structuredClone(fixture.baseline);
  broken.stability.stable = false;
  assert.match(validate({ ...fixture, baseline: broken }).join('\n'), /baseline claims to be unstable/);
});

test('a hand-edited file loses its marker', async () => {
  const fixture = await load();
  const rewritten = JSON.parse(fixture.shippedBaselineText);
  const problems = validate({ ...fixture, shippedBaselineText: JSON.stringify(rewritten, null, 4) });
  assert.deepEqual(problems, []);
  const markerless = JSON.stringify({ ...rewritten, generatedBy: 'by hand' });
  assert.match(validate({ ...fixture, shippedBaselineText: markerless }).join('\n'), /missing its generatedBy marker/);
});