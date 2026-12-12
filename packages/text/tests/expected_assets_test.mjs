// Expected-assets: derivation from the manifest, the four ways a disabled unit
// can be a lie, drift detection against the stored file, and the artifact check
// that must reject both under- and over-packaging.

import assert from "node:assert/strict";
import crypto from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";

import { AssetsError, sha256Hex } from "../scripts/lib/assets.mjs";
import {
  EXPECTED_SCHEMA_VERSION,
  buildExpectedAssets,
  checkExpectedAssets,
  platformNames,
  verifyPackaged,
} from "../scripts/lib/expected.mjs";
import { readJsonFile } from "../scripts/lib/jcs.mjs";
import { assertValid, validate } from "../scripts/lib/schema.mjs";

const packageDir = path.resolve(import.meta.dirname, "..");
const schema = readJsonFile(fs, path.join(packageDir, "assets/schema/expected-assets.schema.json")).value;

/** Real file contents, so size and hash in the fixture come from something on disk. */
const CONTENT = {
  "dict/demo/a.utf8": "alpha",
  "dict/demo/b.utf8": "bravo!",
  "dict/extra/c.utf8": "delta",
};

const CONFIG = {
  variants: { default: { disabledUnits: [] }, slim: { disabledUnits: ["dict-demo"] } },
  platforms: {
    ios: { container: "Demo.bundle", manifestWithinContainer: "assets-manifest.json", generatedFiles: ["Info.plist"] },
    android: { container: "assets", manifestWithinContainer: "assets-manifest.json", generatedFiles: [] },
  },
};

const SOURCES = {
  version: 1,
  units: [
    { unit: "dict-demo", files: ["dict/demo/b.utf8", "dict/demo/a.utf8"] },
    { unit: "extra-demo", files: ["dict/extra/c.utf8"] },
  ],
};

const fileEntry = (filePath) => ({
  path: filePath,
  bytes: Buffer.byteLength(CONTENT[filePath]),
  sha256: sha256Hex(CONTENT[filePath]),
});

const unitEntry = (unit, files) => ({
  unit,
  component: "tokenizer",
  languages: ["zh"],
  attributes: {},
  license: { name: "MIT", textPath: "thirdparty/demo/LICENSE" },
  files: files.map(fileEntry),
});

/** A package tree with a real manifest on disk. */
function fixture({ mutateManifest, config = CONFIG } = {}) {
  const assetsDir = fs.mkdtempSync(path.join(os.tmpdir(), "expected-"));
  const manifest = {
    assetsManifestVersion: 1,
    assetsManifestDigest: "a".repeat(64),
    units: [unitEntry("dict-demo", ["dict/demo/a.utf8", "dict/demo/b.utf8"]), unitEntry("extra-demo", ["dict/extra/c.utf8"])],
  };
  mutateManifest?.(manifest);
  const manifestFile = path.join(assetsDir, "assets-manifest.json");
  fs.writeFileSync(manifestFile, JSON.stringify(manifest));

  return { assetsDir, manifestFile, manifest, sources: structuredClone(SOURCES), config };
}

const build = (tree, variant = "default") =>
  buildExpectedAssets({
    manifest: tree.manifest,
    sources: tree.sources,
    config: tree.config,
    variant,
    assetsDir: tree.assetsDir,
    fs,
    path,
  });

/**
 * Materialises a container directory matching one platform's spec, using the
 * same bytes the fixture hashed.
 */
function materialise(tree, expected, platform, { drop = [], extra = {}, overwrite = {} } = {}) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "artifact-"));
  for (const file of expected.platforms[platform].files) {
    if (drop.includes(file.path)) continue;
    const target = path.join(dir, file.path);
    fs.mkdirSync(path.dirname(target), { recursive: true });
    if (overwrite[file.path] !== undefined) fs.writeFileSync(target, overwrite[file.path]);
    else if (file.path === "assets-manifest.json") fs.copyFileSync(tree.manifestFile, target);
    else fs.writeFileSync(target, CONTENT[file.path]);
  }
  for (const [name, body] of Object.entries(extra)) {
    const target = path.join(dir, name);
    fs.mkdirSync(path.dirname(target), { recursive: true });
    fs.writeFileSync(target, body);
  }
  return dir;
}

const verify = (expected, platform, dir, disabledFiles, allowExtra) =>
  verifyPackaged({ expected, platform, containerDir: dir, disabledFiles, allowExtra, fs, path, crypto });

test("derives one platform entry per declared platform, sorted, with the manifest included", () => {
  const tree = fixture();
  const built = build(tree);
  assert.equal(built.document.schemaVersion, EXPECTED_SCHEMA_VERSION);
  assert.deepEqual(platformNames(CONFIG), ["android", "ios"]);

  const manifestBytes = fs.statSync(tree.manifestFile).size;
  const assetBytes = 5 + 6 + 5;
  for (const name of ["android", "ios"]) {
    const spec = built.document.platforms[name];
    assert.deepEqual(
      spec.files.map((file) => file.path),
      ["assets-manifest.json", "dict/demo/a.utf8", "dict/demo/b.utf8", "dict/extra/c.utf8"],
      `${name} files must be sorted and include the manifest`,
    );
    // The manifest ships too, so its bytes count toward the platform total.
    assert.equal(spec.bytes, manifestBytes + assetBytes, `${name} total must include the manifest`);
    assert.equal(spec.manifestWithinContainer, "assets-manifest.json");
  }
  assert.equal(built.totals.assetBytes, assetBytes);
  assert.equal(built.document.platforms.ios.container, "Demo.bundle");
  assert.deepEqual(built.document.platforms.ios.generatedFiles, ["Info.plist"]);
  assert.deepEqual(built.document.platforms.android.generatedFiles, []);
});

test("the derived document validates against its own schema", () => {
  const built = build(fixture());
  assert.deepEqual(validate(schema, built.document), []);
  assertValid(schema, built.document, "expected-assets");

  const broken = structuredClone(built.document);
  delete broken.variant;
  assert.notDeepEqual(validate(schema, broken), []);

  const extraField = structuredClone(built.document);
  extraField.platforms.ios.surprise = 1;
  assert.notDeepEqual(validate(schema, extraField), [], "additionalProperties must stay closed");
});

test("disabling a unit removes its files from every platform and records what it owned", () => {
  const built = build(fixture(), "slim");
  assert.deepEqual(built.document.units, [{ unit: "extra-demo", files: 1, bytes: 5 }]);
  assert.deepEqual(built.document.disabledUnits, [
    { unit: "dict-demo", files: ["dict/demo/a.utf8", "dict/demo/b.utf8"] },
  ]);
  for (const name of ["android", "ios"]) {
    assert.deepEqual(
      built.document.platforms[name].files.map((file) => file.path),
      ["assets-manifest.json", "dict/extra/c.utf8"],
      `${name} must not carry the disabled unit`,
    );
  }
});

test("a disabled unit that is unknown, absent from the manifest, or everything is an error", () => {
  const unknown = fixture({ config: { ...CONFIG, variants: { default: { disabledUnits: ["dict-nope"] } } } });
  assert.throws(() => build(unknown), (error) => error instanceof AssetsError && /unknown unit/.test(error.message));

  const absent = fixture({ config: { ...CONFIG, variants: { default: { disabledUnits: ["wordlist-demo"] } } } });
  absent.sources.units.push({ unit: "wordlist-demo", files: ["dict/wordlist/d.utf8"] });
  assert.throws(() => build(absent), (error) => error instanceof AssetsError && /does not contain/.test(error.message));

  const empty = fixture({
    config: { ...CONFIG, variants: { default: { disabledUnits: ["dict-demo", "extra-demo"] } } },
  });
  assert.throws(() => build(empty), (error) => error instanceof AssetsError && /empty build/.test(error.message));

  const badId = fixture({ config: { ...CONFIG, variants: { default: { disabledUnits: ["Dict_Demo"] } } } });
  assert.throws(() => build(badId), (error) => error instanceof AssetsError && /kebab-case/.test(error.message));
});

test("an undeclared variant names the ones that exist", () => {
  assert.throws(
    () => build(fixture(), "debug"),
    (error) =>
      error instanceof AssetsError && /"debug" is not declared/.test(error.message) && /default/.test(error.message),
  );
});

test("checkExpectedAssets reports drift field by field, not just 'differs'", () => {
  const built = build(fixture());
  assert.deepEqual(checkExpectedAssets({ stored: structuredClone(built.document), expected: built.document }), []);

  const rehashed = structuredClone(built.document);
  rehashed.platforms.ios.files[1].sha256 = "b".repeat(64);
  assert.deepEqual(checkExpectedAssets({ stored: rehashed, expected: built.document }), [
    'ios: "dict/demo/a.utf8" changed hash',
  ]);

  const resized = structuredClone(built.document);
  resized.platforms.android.files[1].bytes += 1;
  assert.deepEqual(checkExpectedAssets({ stored: resized, expected: built.document }), [
    'android: "dict/demo/a.utf8" changed size',
  ]);

  const staleFile = structuredClone(built.document);
  staleFile.platforms.android.files.push({ path: "dict/demo/gone.utf8", bytes: 1, sha256: "c".repeat(64) });
  assert.deepEqual(checkExpectedAssets({ stored: staleFile, expected: built.document }), [
    'android: "dict/demo/gone.utf8" is stale',
  ]);

  const staleUnit = structuredClone(built.document);
  staleUnit.units.push({ unit: "dict-gone", files: 1, bytes: 1 });
  assert.deepEqual(checkExpectedAssets({ stored: staleUnit, expected: built.document }), ['unit "dict-gone" is stale']);

  // Field-level diff cannot see this one; it must still be reported rather than
  // passing silently.
  const otherVariant = structuredClone(built.document);
  otherVariant.variant = "slim";
  assert.deepEqual(checkExpectedAssets({ stored: otherVariant, expected: built.document }), [
    "documents differ but no field-level difference was found",
  ]);
});

test("a matching artifact passes, and generated files are reported rather than failed", () => {
  const tree = fixture();
  const built = build(tree);
  const dir = materialise(tree, built.document, "ios", { extra: { "Info.plist": "<plist/>" } });
  const result = verify(built.document, "ios", dir);
  assert.deepEqual(result.problems, []);
  assert.deepEqual(result.ignored, ["Info.plist"]);
  assert.deepEqual(result.checked, [
    "assets-manifest.json",
    "dict/demo/a.utf8",
    "dict/demo/b.utf8",
    "dict/extra/c.utf8",
  ]);
});

test("a file that is packaged but not declared fails - over-packaging is a bug", () => {
  const tree = fixture();
  const built = build(tree);
  const dir = materialise(tree, built.document, "android", { extra: { "dict/demo/stray.utf8": "stray" } });
  assert.deepEqual(verify(built.document, "android", dir).problems, [
    "dict/demo/stray.utf8: unexpected file (5 bytes); packaging it was never declared",
  ]);
});

test("--allow-extra covers the app's own files in the shared container, and only those", () => {
  const tree = fixture();
  const built = build(tree);
  const dir = materialise(tree, built.document, "android", {
    extra: {
      "index.android.bundle": "js",
      "dexopt/baseline.prof": "prof",
      "dict/demo/stray.utf8": "stray",
      "dexoptimiser.so": "not under dexopt/",
    },
  });
  const result = verify(built.document, "android", dir, undefined, ["index.android.bundle", "dexopt/"]);
  // The two named extras are reported, not failed. A prefix ends at its slash:
  // `dexopt/` must not swallow `dexoptimiser.so`. Anything under `dict/` is ours,
  // so a stray there still fails even though the app allows extras.
  assert.deepEqual(result.problems, [
    "dexoptimiser.so: unexpected file (17 bytes); packaging it was never declared",
    "dict/demo/stray.utf8: unexpected file (5 bytes); packaging it was never declared",
  ]);
  assert.deepEqual(result.ignored, ["dexopt/baseline.prof", "index.android.bundle"]);
});

test("an allowed extra never hides a declared file with the wrong bytes", () => {
  const tree = fixture();
  const built = build(tree);
  const dir = materialise(tree, built.document, "android", { overwrite: { "dict/demo/a.utf8": "ALPHA" } });
  const result = verify(built.document, "android", dir, undefined, ["dict/"]);
  assert.equal(result.problems.length, 1);
  assert.match(result.problems[0], /^dict\/demo\/a\.utf8: sha256/);
});

test("a declared file that is missing fails - under-packaging is a bug", () => {
  const tree = fixture();
  const built = build(tree);
  const dir = materialise(tree, built.document, "android", { drop: ["dict/demo/b.utf8"] });
  assert.deepEqual(verify(built.document, "android", dir).problems, ["dict/demo/b.utf8: missing from the artifact"]);
});

test("same-size content that was swapped out fails on the hash", () => {
  const tree = fixture();
  const built = build(tree);
  const dir = materialise(tree, built.document, "android", { overwrite: { "dict/demo/a.utf8": "ALPHA" } });
  const result = verify(built.document, "android", dir);
  assert.equal(result.problems.length, 1);
  assert.match(result.problems[0], /^dict\/demo\/a\.utf8: sha256 [0-9a-f]{12}… does not match/);
});

test("a different-size file fails on size before the hash is even computed", () => {
  const tree = fixture();
  const built = build(tree);
  const dir = materialise(tree, built.document, "android", { overwrite: { "dict/demo/a.utf8": "alphalpha" } });
  assert.deepEqual(verify(built.document, "android", dir).problems, ["dict/demo/a.utf8: 9 bytes, expected 5"]);
});

test("an empty artifact reports every expected file as missing", () => {
  const built = build(fixture());
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "artifact-"));
  assert.deepEqual(verify(built.document, "android", dir).problems, [
    "assets-manifest.json: missing from the artifact",
    "dict/demo/a.utf8: missing from the artifact",
    "dict/demo/b.utf8: missing from the artifact",
    "dict/extra/c.utf8: missing from the artifact",
  ]);
});

test("files of a disabled unit that ship anyway are named as such", () => {
  const tree = fixture();
  const built = build(tree, "slim");
  const disabledFiles = new Map([
    ["dict/demo/a.utf8", "dict-demo"],
    ["dict/demo/b.utf8", "dict-demo"],
  ]);
  const dir = materialise(tree, built.document, "android", {
    extra: { "dict/demo/a.utf8": CONTENT["dict/demo/a.utf8"] },
  });
  assert.deepEqual(verify(built.document, "android", dir, disabledFiles).problems, [
    'dict/demo/a.utf8: belongs to disabled unit "dict-demo" but is packaged anyway',
  ]);
});

test("a declared file that is a symbolic link fails, even when the target has the right bytes", () => {
  const tree = fixture();
  const built = build(tree);
  const dir = materialise(tree, built.document, "android");

  // Outside the container, with exactly the content the manifest declares: a
  // verifier that followed the link would hash the right bytes and pass, while
  // the container itself contains no copy of the file.
  const outside = path.join(fs.mkdtempSync(path.join(os.tmpdir(), "outside-")), "a.utf8");
  fs.writeFileSync(outside, CONTENT["dict/demo/a.utf8"]);
  fs.rmSync(path.join(dir, "dict/demo/a.utf8"));
  fs.symlinkSync(outside, path.join(dir, "dict/demo/a.utf8"));

  const result = verify(built.document, "android", dir);
  assert.deepEqual(result.problems, ["dict/demo/a.utf8: is a symbolic link, not a packaged file"]);
  assert.ok(!result.checked.includes("dict/demo/a.utf8"));
});

test("a directory replaced by a symbolic link is reported, and its contents as missing", () => {
  const tree = fixture();
  const built = build(tree);
  const dir = materialise(tree, built.document, "android");

  const moved = path.join(fs.mkdtempSync(path.join(os.tmpdir(), "moved-")), "demo");
  fs.renameSync(path.join(dir, "dict/demo"), moved);
  fs.symlinkSync(moved, path.join(dir, "dict/demo"));

  const { problems } = verify(built.document, "android", dir);
  assert.deepEqual(problems, [
    "dict/demo: is a symbolic link, not a packaged file",
    "dict/demo/a.utf8: missing from the artifact",
    "dict/demo/b.utf8: missing from the artifact",
  ]);
});

test("a container that is itself a symbolic link is refused", () => {
  const tree = fixture();
  const built = build(tree);
  const dir = materialise(tree, built.document, "android");
  const link = path.join(fs.mkdtempSync(path.join(os.tmpdir(), "link-")), "assets");
  fs.symlinkSync(dir, link);

  assert.throws(() => verify(built.document, "android", link), (error) => error instanceof AssetsError && /is a symbolic link/.test(error.message));
});

test("the verifier refuses to run against a missing container or unknown platform", () => {
  const built = build(fixture());
  assert.throws(
    () => verify(built.document, "windows", os.tmpdir()),
    (error) => error instanceof AssetsError && /not declared/.test(error.message),
  );
  assert.throws(
    () => verify(built.document, "android", path.join(os.tmpdir(), "definitely-not-here")),
    (error) => error instanceof AssetsError && /is not a directory/.test(error.message),
  );
});

test("the committed expected-assets.json is what the current manifest derives", () => {
  const stored = readJsonFile(fs, path.join(packageDir, "assets/expected-assets.json")).value;
  const built = buildExpectedAssets({
    manifest: readJsonFile(fs, path.join(packageDir, "assets/assets-manifest.json")).value,
    sources: readJsonFile(fs, path.join(packageDir, "assets/assets-sources.json")).value,
    config: readJsonFile(fs, path.join(packageDir, "assets/build-config.json")).value,
    variant: stored.variant,
    assetsDir: path.join(packageDir, "assets"),
    fs,
    path,
  });
  assert.deepEqual(checkExpectedAssets({ stored, expected: built.document }), []);
  assert.deepEqual(validate(schema, stored), []);
});