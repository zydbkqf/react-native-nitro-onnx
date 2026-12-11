// Asset manifest: the generator's guarantees, and the three schema failures the
// gate asks for (missing field, wrong type, unknown field).

import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";

import {
  AssetsError,
  assertSafePath,
  assertSourcesShape,
  buildManifest,
  checkManifest,
  manifestDigest,
} from "../scripts/lib/assets.mjs";
import { readJsonFile } from "../scripts/lib/jcs.mjs";
import { assertSupportedSchema, validate } from "../scripts/lib/schema.mjs";

const packageDir = path.resolve(import.meta.dirname, "..");
const schema = readJsonFile(fs, path.join(packageDir, "assets/schema/assets-manifest.schema.json")).value;

/** Builds a throwaway package tree with two files and a licence text. */
function fixture({ mutateSources } = {}) {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "assets-"));
  fs.mkdirSync(path.join(root, "dict", "demo"), { recursive: true });
  fs.mkdirSync(path.join(root, "thirdparty", "demo"), { recursive: true });
  fs.writeFileSync(path.join(root, "dict", "demo", "a.utf8"), "alpha");
  fs.writeFileSync(path.join(root, "dict", "demo", "b.utf8"), "bravo!");
  fs.writeFileSync(path.join(root, "thirdparty", "demo", "LICENSE"), "MIT\n");

  const sources = {
    version: 1,
    units: [
      {
        unit: "dict-demo",
        component: "tokenizer",
        languages: ["zh"],
        attributes: {},
        license: {
          name: "MIT",
          textPath: "thirdparty/demo/LICENSE",
          redistribution: "allowed-with-notice",
          notice: "demo, MIT",
        },
        sourceUrl: "https://example.invalid/demo",
        sourceVersion: "v1.2.3",
        files: ["dict/demo/a.utf8", "dict/demo/b.utf8"],
      },
    ],
  };
  mutateSources?.(sources);
  return { root, sources };
}

const build = ({ root, sources }) => buildManifest({ sources, rootDir: root, fs, path });

test("the schema itself only uses keywords the validator implements", () => {
  assertSupportedSchema(schema);
});

test("a built manifest validates and carries its own digest", () => {
  const { manifest } = build(fixture());
  assert.deepEqual(validate(schema, manifest), []);
  assert.equal(manifestDigest(manifest), manifest.assetsManifestDigest);
  assert.equal(manifest.units[0].files.length, 2);
  assert.equal(manifest.units[0].files[0].path, "dict/demo/a.utf8");
  assert.equal(manifest.schemaVersion, 1);
});

test("schema rejects a missing required field", () => {
  const { manifest } = build(fixture());
  delete manifest.units[0].sourceVersion;
  const problems = validate(schema, manifest).join("\n");
  assert.match(problems, /missing required field "sourceVersion"/);
});

test("schema rejects a wrong type", () => {
  const { manifest } = build(fixture());
  manifest.units[0].files[0].bytes = "6";
  assert.match(validate(schema, manifest).join("\n"), /bytes: expected integer, got string/);

  const other = build(fixture()).manifest;
  other.units[0].languages = "zh";
  assert.match(validate(schema, other).join("\n"), /languages: expected array, got string/);
});

test("schema rejects an unknown field", () => {
  const { manifest } = build(fixture());
  manifest.units[0].checksum = "trust me";
  assert.match(validate(schema, manifest).join("\n"), /unknown field/);
});

test("the digest does not depend on the order units and files are declared in", () => {
  const first = build(fixture()).manifest;
  const second = build(
    fixture({
      mutateSources: (sources) => {
        sources.units[0].files = ["dict/demo/b.utf8", "dict/demo/a.utf8"];
      },
    }),
  ).manifest;
  assert.equal(first.assetsManifestDigest, second.assetsManifestDigest);
});

test("a licence edit changes the digest", () => {
  // Deliberate: the licence is part of the release's legal identity, so history
  // computed under a different statement must not look identical.
  const first = build(fixture()).manifest;
  const second = build(
    fixture({
      mutateSources: (sources) => {
        sources.units[0].license.notice = "demo, MIT, with an extra line";
      },
    }),
  ).manifest;
  assert.notEqual(first.assetsManifestDigest, second.assetsManifestDigest);
});

test("a content change changes the file hash and the digest", () => {
  const fixtureOne = fixture();
  const before = build(fixtureOne).manifest;
  fs.writeFileSync(path.join(fixtureOne.root, "dict", "demo", "a.utf8"), "alpHa");
  const after = build(fixtureOne).manifest;
  assert.notEqual(before.units[0].files[0].sha256, after.units[0].files[0].sha256);
  assert.notEqual(before.assetsManifestDigest, after.assetsManifestDigest);
});

test("checkManifest reports a stale file and a tampered digest separately", () => {
  const { manifest } = build(fixture());
  assert.deepEqual(checkManifest({ stored: manifest, expected: manifest }), []);

  const stale = structuredClone(manifest);
  stale.units[0].attributes = { yoFolding: true };
  const staleProblems = checkManifest({ stored: stale, expected: manifest }).join("\n");
  assert.match(staleProblems, /hashes to/);

  const edited = structuredClone(manifest);
  edited.assetsManifestDigest = "0".repeat(64);
  assert.match(checkManifest({ stored: edited, expected: edited }).join("\n"), /content hashes to/);
});

test("a file listed by two units is rejected", () => {
  const { root, sources } = fixture();
  const second = structuredClone(sources.units[0]);
  second.unit = "dict-demo-two";
  sources.units.push(second);
  assert.throws(() => build({ root, sources }), /listed by both/);
});

test("a missing file fails the build instead of being skipped", () => {
  const { root, sources } = fixture();
  fs.rmSync(path.join(root, "dict", "demo", "b.utf8"));
  assert.throws(() => build({ root, sources }), /does not exist/);
});

test("a missing licence text fails the build", () => {
  const { root, sources } = fixture();
  fs.rmSync(path.join(root, "thirdparty", "demo", "LICENSE"));
  assert.throws(() => build({ root, sources }), /licence text .* is missing/);
});

test("sourceVersion must pin a tag, not a moving ref", () => {
  for (const version of ["master", "main", "latest"]) {
    const { root, sources } = fixture({
      mutateSources: (document) => {
        document.units[0].sourceVersion = version;
      },
    });
    assert.throws(() => build({ root, sources }), /must pin a tag/, version);
  }
});

test("paths may not escape the package", () => {
  for (const bad of ["/etc/passwd", "../secrets", "dict//a", "dict/./a", "dict\\a"]) {
    assert.throws(() => assertSafePath(bad, "test"), AssetsError, bad);
  }
  assert.doesNotThrow(() => assertSafePath("dict/jieba/jieba.dict.utf8", "test"));
});

test("an empty source list is rejected, so a broken fetch cannot look finished", () => {
  assert.throws(() => assertSourcesShape({ version: 1, units: [] }), /non-empty array/);
});