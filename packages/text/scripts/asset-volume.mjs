#!/usr/bin/env node
// Compares assets/expected-assets.json with assets/volume-baseline.json.
//
//   npm run check:asset-volume     fail when something grew too much
//   npm run gen:asset-volume       accept the current sizes as the new baseline
//
// Two different gates live here, and they fail differently on purpose:
//
//   - An asset that was never there before fails outright, no percentage. A new
//     12 MB dictionary is not "a 3% increase"; it is a decision nobody made.
//   - An asset that already existed may grow a little (5% per unit, 2% for the
//     platform total) and still pass, because compression, alignment and a
//     dictionary re-export all move bytes without anyone adding a file. Past the
//     threshold the run fails and asks for the baseline to be updated
//     deliberately, so the size change shows up in a reviewable diff.
//
// Check mode never writes. Accepting growth is `gen:asset-volume`, which is a
// separate, visible action. The comparison itself lives in lib/volume.mjs so it
// can be tested without touching the filesystem.

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { readJsonFile, formatJsonFile } from "./lib/jcs.mjs";
import { VOLUME_BASELINE_VERSION, DEFAULT_THRESHOLDS, buildBaseline, compareVolume, snapshot } from "./lib/volume.mjs";

const scriptDir = path.dirname(fileURLToPath(import.meta.url));
const assetsDir = path.resolve(scriptDir, "..", "assets");
const expectedFile = path.join(assetsDir, "expected-assets.json");
const baselineFile = path.join(assetsDir, "volume-baseline.json");

const argValue = (name) => {
  const index = process.argv.indexOf(`--${name}`);
  if (index === -1) return undefined;
  const value = process.argv[index + 1];
  return value === undefined || value.startsWith("--") ? undefined : value;
};

const write = process.argv.includes("--write");

if (!fs.existsSync(expectedFile)) {
  console.error("asset-volume: assets/expected-assets.json is missing; run gen:expected-assets first");
  process.exit(2);
}
if (!write && !fs.existsSync(baselineFile)) {
  console.error("asset-volume: assets/volume-baseline.json is missing; run gen:asset-volume first");
  process.exit(2);
}

const current = snapshot(readJsonFile(fs, expectedFile).value);

if (write) {
  // The package version whose artifacts these numbers describe. Bump it when the
  // baseline is re-taken for a release, not for every size change.
  const previousVersion = fs.existsSync(baselineFile) ? readJsonFile(fs, baselineFile).value.version : "unknown";
  const baseline = buildBaseline({ version: argValue("version") ?? previousVersion, current, thresholds: DEFAULT_THRESHOLDS });
  fs.writeFileSync(baselineFile, formatJsonFile(baseline), "utf8");
  console.log(
    `asset-volume: baseline written (${Object.keys(current.units).length} unit(s), ` +
      `${Object.keys(current.platforms).length} platform(s))`,
  );
  process.exit(0);
}

const baseline = readJsonFile(fs, baselineFile).value;
if (baseline.baselineVersion !== VOLUME_BASELINE_VERSION) {
  console.error(`asset-volume: baseline schema v${baseline.baselineVersion} is not supported`);
  process.exit(2);
}

const thresholds = baseline.thresholds ?? DEFAULT_THRESHOLDS;
const { failures, notes } = compareVolume({ current, baseline, thresholds });

for (const note of notes) console.log(`  ${note}`);

if (failures.length > 0) {
  console.error(`asset-volume: ${failures.length} regression(s) against baseline ${baseline.version}`);
  for (const failure of failures) console.error(`  - ${failure}`);
  console.error("  If the change is intended, run `npm run gen:asset-volume` and commit the baseline diff.");
  process.exit(1);
}

console.log(
  `asset-volume: ok against baseline ${baseline.version} ` +
    `(unit limit ${thresholds.unitPercent}%, container limit ${thresholds.containerPercent}%)`,
);