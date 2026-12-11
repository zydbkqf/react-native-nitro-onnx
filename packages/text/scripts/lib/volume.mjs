// Size regression comparison between what a build variant expects today and the
// baseline it is measured against.
//
// Two gates, deliberately different:
//   - an asset that did not exist before fails outright, no percentage: a new
//     12 MB dictionary is a decision, not a 3% increase;
//   - an asset that already existed may grow a little (5% per unit, 2% for the
//     platform total) and still pass, because compression and alignment move
//     bytes without anyone adding a file. Past that the run fails and asks for
//     the baseline to be re-taken on purpose.

export const VOLUME_BASELINE_VERSION = 1;
export const DEFAULT_THRESHOLDS = { unitPercent: 5, containerPercent: 2 };

/**
 * @param {any} expected assets/expected-assets.json
 * @returns {{ units: Record<string, number>, platforms: Record<string, number> }}
 */
export function snapshot(expected) {
  const units = {};
  for (const unit of expected.units ?? []) units[unit.unit] = unit.bytes;
  const platforms = {};
  for (const [name, platform] of Object.entries(expected.platforms ?? {})) platforms[name] = platform.bytes;
  return { units, platforms };
}

/**
 * @param {{ version: string, current: {units: Record<string, number>, platforms: Record<string, number>}, thresholds?: {unitPercent: number, containerPercent: number} }} input
 */
export function buildBaseline({ version, current, thresholds = DEFAULT_THRESHOLDS }) {
  return {
    baselineVersion: VOLUME_BASELINE_VERSION,
    version,
    thresholds,
    units: { ...current.units },
    platforms: { ...current.platforms },
  };
}

const percentOf = (oldBytes, newBytes) => (oldBytes === 0 ? Infinity : ((newBytes - oldBytes) / oldBytes) * 100);
const formatPercent = (value) =>
  Number.isFinite(value) ? `${value >= 0 ? "+" : ""}${value.toFixed(2)}%` : "new";

/**
 * @param {{
 *   current: {units: Record<string, number>, platforms: Record<string, number>},
 *   baseline: any,
 *   thresholds?: {unitPercent: number, containerPercent: number},
 * }} input
 * @returns {{ failures: string[], notes: string[] }}
 */
export function compareVolume({ current, baseline, thresholds = DEFAULT_THRESHOLDS }) {
  const failures = [];
  const notes = [];

  const compare = (kind, name, oldBytes, newBytes, limit) => {
    if (newBytes === oldBytes) return;
    const percent = percentOf(oldBytes, newBytes);
    if (!Number.isFinite(percent)) {
      failures.push(`${kind} "${name}" is new (${newBytes} bytes); a new asset needs its own decision, not a threshold`);
      return;
    }
    if (percent > limit) {
      failures.push(`${kind} "${name}" grew ${formatPercent(percent)} (${oldBytes} -> ${newBytes} bytes), limit ${limit}%`);
      return;
    }
    if (percent > 0) notes.push(`${kind} "${name}" ${formatPercent(percent)} (${oldBytes} -> ${newBytes} bytes)`);
  };

  for (const [name, bytes] of Object.entries(current.units)) {
    if (!(name in baseline.units)) {
      failures.push(`unit "${name}" is new (${bytes} bytes); a new unit needs its own decision, not a threshold`);
      continue;
    }
    compare("unit", name, baseline.units[name], bytes, thresholds.unitPercent);
  }
  for (const name of Object.keys(baseline.units)) {
    if (!(name in current.units)) notes.push(`unit "${name}" is no longer packaged (was ${baseline.units[name]} bytes)`);
  }

  for (const [name, bytes] of Object.entries(current.platforms)) {
    if (!(name in baseline.platforms)) {
      failures.push(`platform "${name}" is new (${bytes} bytes)`);
      continue;
    }
    compare("platform", name, baseline.platforms[name], bytes, thresholds.containerPercent);
  }

  return { failures, notes };
}