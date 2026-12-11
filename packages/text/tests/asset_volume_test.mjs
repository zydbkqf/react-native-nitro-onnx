// Volume gate: growth inside the thresholds passes with a note, growth past them
// fails with a number, and a newly packaged asset fails regardless of size — a
// new unit is a decision to be taken, not a percentage to be tolerated.

import assert from "node:assert/strict";
import test from "node:test";

import { DEFAULT_THRESHOLDS, buildBaseline, compareVolume, snapshot } from "../scripts/lib/volume.mjs";

const current = { units: { "dict-jieba": 5_590_943 }, platforms: { android: 5_591_996, ios: 5_591_996 } };
const baseline = buildBaseline({ version: "0.3.18", current, thresholds: DEFAULT_THRESHOLDS });

const bytesFor = (oldBytes, percent) => Math.round(oldBytes * (1 + percent / 100));

test("an unchanged tree passes with nothing to say", () => {
  const { failures, notes } = compareVolume({ current, baseline });
  assert.deepEqual(failures, []);
  assert.deepEqual(notes, []);
});

test("growth inside both limits passes but is reported", () => {
  const grown = {
    units: { "dict-jieba": bytesFor(5_590_943, 4) },
    platforms: { android: bytesFor(5_591_996, 1.5), ios: 5_591_996 },
  };
  const { failures, notes } = compareVolume({ current: grown, baseline });
  assert.deepEqual(failures, []);
  assert.equal(notes.length, 2);
  assert.match(notes[0], /unit "dict-jieba" \+4\.00%/);
  assert.match(notes[1], /platform "android" \+1\.50%/);
});

test("growth past the unit limit fails with the measured number", () => {
  const grown = { ...current, units: { "dict-jieba": bytesFor(5_590_943, 20) } };
  const { failures } = compareVolume({ current: grown, baseline });
  assert.equal(failures.length, 1);
  assert.match(failures[0], /unit "dict-jieba" grew \+20\.00%/);
  assert.match(failures[0], /limit 5%/);
});

test("a unit inside 5% still fails the container total past 2%", () => {
  // 6 MB of dictionary in a 5.6 MB container: the unit itself is under 5%, the
  // container is not. The two gates are independent on purpose.
  const grown = {
    units: { "dict-jieba": bytesFor(5_590_943, 4.9) },
    platforms: { android: bytesFor(5_591_996, 4), ios: 5_591_996 },
  };
  const { failures } = compareVolume({ current: grown, baseline });
  assert.equal(failures.length, 1);
  assert.match(failures[0], /platform "android" grew \+4\.00%/);
  assert.match(failures[0], /limit 2%/);
});

test("a new unit fails whatever its size", () => {
  const grown = { ...current, units: { ...current.units, "dict-hunspell": 42 } };
  const { failures } = compareVolume({ current: grown, baseline });
  assert.deepEqual(failures, ['unit "dict-hunspell" is new (42 bytes); a new unit needs its own decision, not a threshold']);
});

test("a new platform fails instead of being skipped", () => {
  const grown = { ...current, platforms: { ...current.platforms, windows: 5_591_996 } };
  const { failures } = compareVolume({ current: grown, baseline });
  assert.deepEqual(failures, ['platform "windows" is new (5591996 bytes)']);
});

test("a unit that stopped being packaged is a note, not a failure", () => {
  const shrunk = { units: {}, platforms: current.platforms };
  const { failures, notes } = compareVolume({ current: shrunk, baseline });
  assert.deepEqual(failures, []);
  assert.deepEqual(notes, ['unit "dict-jieba" is no longer packaged (was 5590943 bytes)']);
});

test("snapshot flattens expected-assets into unit and platform byte counts", () => {
  const expected = {
    units: [{ unit: "dict-jieba", bytes: 5_590_943 }],
    platforms: { ios: { container: "NitroOnnxTextAssets.bundle", bytes: 5_591_996 } },
  };
  assert.deepEqual(snapshot(expected), {
    units: { "dict-jieba": 5_590_943 },
    platforms: { ios: 5_591_996 },
  });
});

test("a re-taken baseline records its own version and thresholds", () => {
  const next = buildBaseline({ version: "0.3.19", current });
  assert.equal(next.version, "0.3.19");
  assert.equal(next.baselineVersion, 1);
  assert.deepEqual(next.thresholds, { unitPercent: 5, containerPercent: 2 });
  assert.deepEqual(next.units, current.units);
});