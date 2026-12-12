// Consistency checks for the GEC baseline: the product may only claim what the
// config and the eval set actually say. Everything here is a hard failure -
// these are the fields a later reader would use to trust the number.

import { createHash } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
export const PACKAGE_ROOT = path.resolve(HERE, '..', '..');

const sha256 = (text) => createHash('sha256').update(text).digest('hex');

export function validate({ config, baseline, evalSetText, shippedBaselineText }) {
  const problems = [];

  // The eval set is identified by content, not by path: same path with different
  // sentences would silently reuse the metric name.
  const evalDigest = sha256(evalSetText);
  if (config.evalSet?.sha256 !== evalDigest) {
    problems.push(`config evalSet.sha256 is ${config.evalSet?.sha256}, the file is ${evalDigest}`);
  }
  if (config.evalSet?.bytes !== Buffer.byteLength(evalSetText)) {
    problems.push(`config evalSet.bytes is ${config.evalSet?.bytes}, the file is ${Buffer.byteLength(evalSetText)}`);
  }
  if (baseline.evalSet?.sha256 !== config.evalSet?.sha256) {
    problems.push('baseline was generated from a different eval set than the config names');
  }

  const kinds = { error: 0, clean: 0, ambiguous: 0 };
  for (const line of evalSetText.split('\n')) {
    if (!line.trim()) continue;
    const row = JSON.parse(line);
    if (!(row.kind in kinds)) problems.push(`eval row ${row.id} has unknown kind ${row.kind}`);
    else kinds[row.kind] += 1;
    if (row.kind !== 'ambiguous' && (!Array.isArray(row.gold) || row.gold.length === 0)) {
      problems.push(`eval row ${row.id} is scored but carries no gold`);
    }
    if (row.kind === 'ambiguous' && row.gold.length !== 0) {
      problems.push(`eval row ${row.id} is ambiguous but carries gold - one of the two is wrong`);
    }
  }
  for (const [kind, declared] of Object.entries(config.evalSet?.counts ?? {})) {
    if (kinds[kind] !== declared) problems.push(`config counts ${kind}=${declared}, the file holds ${kinds[kind]}`);
  }

  for (const artifact of config.model?.artifacts ?? []) {
    const shipped = baseline.model?.artifacts?.find((entry) => entry.name === artifact.name);
    if (!shipped) {
      problems.push(`baseline does not name artifact ${artifact.name}`);
    } else if (shipped.sha256 !== artifact.sha256 || shipped.bytes !== artifact.bytes) {
      problems.push(`baseline artifact ${artifact.name} disagrees with the config`);
    }
  }

  const tool = baseline.evalTool ?? {};
  if (tool.library !== 'nltk') problems.push('evalTool.library must be nltk - the GLEU implementation is pinned');
  if (!/^\d+\.\d+/.test(String(tool.version ?? ''))) problems.push('evalTool.version must be a pinned version');
  if (tool.minLen !== 1 || tool.maxLen !== 4) problems.push('evalTool orders must be 1..4');
  if (tool.aggregation !== 'macro') problems.push('evalTool.aggregation must be macro: per-sentence then average');

  if (baseline.decode?.strategy !== 'greedy') problems.push('decode.strategy must be greedy');
  if (baseline.decode?.eos == null || baseline.decode.eos === baseline.decode.decoderStart) {
    problems.push('decode.eos must be present and must not equal decoderStart');
  }
  if (!baseline.runtime?.executionProvider) problems.push('runtime.executionProvider is required - "CPU" alone is not a provider');
  if (!(baseline.runtime?.intraOpThreads > 0)) problems.push('runtime.intraOpThreads must be positive');

  // Threshold units differ on purpose: reading all three as percent is the
  // failure mode §12 calls out.
  const metrics = baseline.metrics ?? {};
  for (const key of ['exactMatch', 'gleu']) {
    if (!(metrics[key]?.value >= 0 && metrics[key]?.value <= 1)) problems.push(`${key}.value must be a ratio in [0,1]`);
    if (!(metrics[key]?.threshold?.relative > 0)) problems.push(`${key}.threshold must be relative`);
  }
  if (!(metrics.overCorrection?.value >= 0 && metrics.overCorrection?.value <= 1)) {
    problems.push('overCorrection.value must be a ratio in [0,1]');
  }
  if (!(metrics.overCorrection?.threshold?.absolutePp > 0)) {
    problems.push('overCorrection.threshold must be absolutePp');
  }
  if (metrics.overCorrection?.threshold?.relative != null) {
    problems.push('overCorrection.threshold is absolute; a relative one means the units were mixed');
  }

  const account = baseline.sampleAccount ?? {};
  if (account.evaluated + account.skipped + account.failed !== account.total) {
    problems.push(`sample account does not add up: ${account.evaluated}+${account.skipped}+${account.failed} != ${account.total}`);
  }
  if (account.total !== kinds.error + kinds.clean + kinds.ambiguous) {
    problems.push('sample account total does not match the eval set');
  }
  if (account.skipped !== kinds.ambiguous) problems.push('ambiguous rows must be the skipped ones');
  if ((account.skippedDetail ?? []).length !== account.skipped) problems.push('skippedDetail must list every skipped row');

  if (baseline.stability?.stable !== true) problems.push('baseline claims to be unstable');
  for (const [key, delta] of Object.entries(baseline.stability?.deltasPp ?? {})) {
    const tolerance = baseline.stability?.tolerancePp?.[key];
    if (!(tolerance >= 0)) problems.push(`no tolerance recorded for ${key}`);
    else if (delta > tolerance) problems.push(`${key} delta ${delta}pp exceeds tolerance ${tolerance}pp`);
  }

  if (!/^[0-9a-f]{64}$/.test(String(baseline.inputsHash ?? ''))) problems.push('inputsHash must be a sha256');

  // The generated file says it is generated; a hand edit tends to break this.
  if (!String(shippedBaselineText ?? '').includes('"generatedBy": "packages/text/scripts/gen-gec-baseline.py"')) {
    problems.push('baseline is missing its generatedBy marker');
  }

  return problems;
}

export async function check({ root = PACKAGE_ROOT } = {}) {
  const configPath = path.join(root, 'assets', 'gec-eval-config.json');
  const config = JSON.parse(await readFile(configPath, 'utf8'));
  const evalSetText = await readFile(path.join(root, config.evalSet.path), 'utf8');
  const shippedBaselineText = await readFile(path.join(root, 'assets', 'gec-baseline.json'), 'utf8');
  const baseline = JSON.parse(shippedBaselineText);
  return validate({ config, baseline, evalSetText, shippedBaselineText });
}