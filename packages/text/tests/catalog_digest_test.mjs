// Catalog digests: the whitelist has to be complete in both directions, and the
// two opposite assertions (semantic changes move the digest, prose does not) are
// what keep the field from becoming noise.

import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";

import {
  artifactsDigest,
  assertCatalogSemantics,
  assertDeclarationShape,
  catalogEntryDigest,
  checkDeclarationAgainstSchema,
  tokenizerDigest,
} from "../scripts/lib/catalog.mjs";
import { readJsonFile, sha256OfText } from "../scripts/lib/jcs.mjs";
import { validate } from "../scripts/lib/schema.mjs";

const packageDir = path.resolve(import.meta.dirname, "..");
const schema = readJsonFile(fs, path.join(packageDir, "assets/schema/model-catalog.schema.json")).value;
const declaration = readJsonFile(fs, path.join(packageDir, "assets/catalog-semantic-fields.json")).value;

const hex = (seed) => seed.repeat(64).slice(0, 64);

function entry() {
  return {
    id: "demo-nli-small",
    task: "nli",
    revision: "abc123",
    architecture: "single-graph",
    artifacts: [
      { role: "model", path: "model.onnx", sha256: hex("a"), bytes: 1000 },
      { role: "init", path: "init.onnx", sha256: hex("b"), bytes: 200, externalData: [
        { path: "model.onnx.data", sha256: hex("c"), bytes: 900 },
      ] },
    ],
    languages: ["en"],
    activation: "softmax",
    outputKind: "logits",
    outputs: { logits: "logits" },
    id2label: ["entailment", "neutral", "contradiction"],
    premiseSide: "first",
    maxLength: 512,
    specialTokens: { eos: 2, pad: 0 },
    tokenizer: {
      revision: "abc123",
      files: [{ path: "tokenizer.json", sha256: hex("d"), bytes: 500 }],
    },
    chunkAggregation: null,
    notes: "picked for size",
    license: "MIT",
    sourceUrl: "https://example.invalid/model",
    addedAt: "2026-12-11",
  };
}

test("the declared whitelist covers exactly the schema fields", () => {
  assertDeclarationShape(declaration);
  assert.deepEqual(checkDeclarationAgainstSchema(schema, declaration), []);
});

test("completeness fails when a schema field is not classified", () => {
  const shrunk = { ...declaration, fields: declaration.fields.filter((name) => name !== "premiseSide") };
  const problems = checkDeclarationAgainstSchema(schema, shrunk).join("\n");
  assert.match(problems, /"premiseSide" is neither semantic nor excluded/);
});

test("completeness fails when the declaration names a field the schema does not have", () => {
  const grown = { ...declaration, excluded: [...declaration.excluded, "premiseOrder"] };
  const problems = checkDeclarationAgainstSchema(schema, grown).join("\n");
  assert.match(problems, /"premiseOrder", which is not an entry field/);
});

test("a field listed as both semantic and excluded is rejected", () => {
  assert.throws(
    () => assertDeclarationShape({ ...declaration, excluded: [...declaration.excluded, "activation"] }),
    /both semantic and excluded/,
  );
});

test("a sample entry validates against the catalog schema", () => {
  assert.deepEqual(validate(schema, { catalogSchemaVersion: 1, entries: [entry()] }), []);
});

test("a semantic change moves catalogEntryDigest", () => {
  const base = entry();
  const before = catalogEntryDigest(base, declaration);

  for (const mutate of [
    (copy) => { copy.premiseSide = "second"; },
    (copy) => { copy.id2label = ["entailment", "contradiction", "neutral"]; },
    (copy) => { copy.activation = "sigmoid"; },
    (copy) => { copy.maxLength = 256; },
    (copy) => { copy.chunkAggregation = { strategy: "token-weighted-mean", normalization: "l2" }; },
    (copy) => { copy.tokenizer = { ...copy.tokenizer, revision: "def456" }; },
  ]) {
    const copy = structuredClone(base);
    mutate(copy);
    assert.notEqual(catalogEntryDigest(copy, declaration), before, mutate.toString());
  }
});

test("prose and bookkeeping changes leave catalogEntryDigest alone", () => {
  const base = entry();
  const before = catalogEntryDigest(base, declaration);

  for (const mutate of [
    (copy) => { copy.notes = "rewritten"; },
    (copy) => { copy.license = "Apache-2.0"; },
    (copy) => { copy.sourceUrl = "https://example.invalid/other"; },
    (copy) => { copy.addedAt = "2027-01-01"; },
    (copy) => { copy.id = "renamed"; },
  ]) {
    const copy = structuredClone(base);
    mutate(copy);
    assert.equal(catalogEntryDigest(copy, declaration), before, mutate.toString());
  }
});

test("a missing field hashes the same as an explicit null", () => {
  const base = entry();
  const withNull = { ...base, labelMapping: null };
  const without = structuredClone(base);
  delete without.labelMapping;
  assert.equal(catalogEntryDigest(withNull, declaration), catalogEntryDigest(without, declaration));
});

test("the digest is versioned, so a rule change cannot reuse a name", () => {
  // The version is part of the hashed input, not just metadata next to it.
  assert.notEqual(
    catalogEntryDigest(entry(), declaration),
    sha256OfText(`{"catalogEntryDigestVersion":2}`),
  );
});

test("tokenizerDigest follows the documented line format", () => {
  const tokenizer = {
    revision: "abc123",
    files: [
      { path: "b.json", sha256: hex("e"), bytes: 1 },
      { path: "a.json", sha256: hex("f"), bytes: 2 },
    ],
  };
  const expected = sha256OfText(`${["a.json", "b.json"]
    .map((name) => `${name}:${name === "a.json" ? hex("f") : hex("e")}\n`)
    .join("")}`);
  assert.equal(tokenizerDigest(tokenizer), expected);
});

test("tokenizerDigest sorts by path, not by the assembled line", () => {
  // `a` is a prefix of `a!`, which is the one case where the two orders differ:
  // comparing whole lines compares ":" (0x3A) against "!" (0x21) at the point
  // the paths diverge, so a line sort would put "a!:..." first.
  const tokenizer = {
    revision: "r",
    files: [
      { path: "a!", sha256: hex("2"), bytes: 1 },
      { path: "a", sha256: hex("1"), bytes: 1 },
    ],
  };
  const byPath = sha256OfText(`a:${hex("1")}\na!:${hex("2")}\n`);
  assert.equal(tokenizerDigest(tokenizer), byPath);

  const byLine = sha256OfText(`a!:${hex("2")}\na:${hex("1")}\n`);
  assert.notEqual(tokenizerDigest(tokenizer), byLine);
});

test("tokenizerDigest ignores the declaration order of files", () => {
  const files = [
    { path: "a.json", sha256: hex("1"), bytes: 1 },
    { path: "b.json", sha256: hex("2"), bytes: 1 },
  ];
  assert.equal(
    tokenizerDigest({ revision: "r", files }),
    tokenizerDigest({ revision: "r", files: [...files].reverse() }),
  );
});

test("tokenizerDigest changes when any file hash changes", () => {
  const tokenizer = { revision: "r", files: [{ path: "tokenizer.json", sha256: hex("1"), bytes: 1 }] };
  const changed = structuredClone(tokenizer);
  changed.files[0].sha256 = hex("2");
  assert.notEqual(tokenizerDigest(tokenizer), tokenizerDigest(changed));
});

test("artifactsDigest covers external data too", () => {
  const base = entry();
  const before = artifactsDigest(base);

  const weights = structuredClone(base);
  weights.artifacts[0].sha256 = hex("9");
  assert.notEqual(artifactsDigest(weights), before);

  // An external-data swap is exactly the change a per-graph hash cannot see.
  const external = structuredClone(base);
  external.artifacts[1].externalData[0].sha256 = hex("8");
  assert.notEqual(artifactsDigest(external), before);
});

test("artifactsDigest ignores artifact declaration order", () => {
  const base = entry();
  const shuffled = structuredClone(base);
  shuffled.artifacts.reverse();
  assert.equal(artifactsDigest(shuffled), artifactsDigest(base));
});
test("path uniqueness: the sample entry passes", () => {
  assert.doesNotThrow(() => assertCatalogSemantics({ entries: [entry()] }));
});

test("path uniqueness: duplicate tokenizer file paths are rejected", () => {
  const catalog = { entries: [entry()] };
  catalog.entries[0].tokenizer.files.push({
    path: catalog.entries[0].tokenizer.files[0].path,
    sha256: hex("d"),
    bytes: 7,
  });
  assert.throws(() => assertCatalogSemantics(catalog), /tokenizer\.files: ".*" appears twice/);
});

test("path uniqueness: duplicate artifact paths are rejected", () => {
  const catalog = { entries: [entry()] };
  catalog.entries[0].artifacts[1].path = catalog.entries[0].artifacts[0].path;
  assert.throws(() => assertCatalogSemantics(catalog), /artifacts: ".*" appears twice/);
});

test("path uniqueness: external data shared with identical bytes is allowed", () => {
  const catalog = { entries: [entry()] };
  const artifact = catalog.entries[0].artifacts[1];
  catalog.entries[0].artifacts[0].externalData = structuredClone(artifact.externalData);
  assert.doesNotThrow(() => assertCatalogSemantics(catalog));
});

test("path uniqueness: the same external path with different bytes is rejected", () => {
  const catalog = { entries: [entry()] };
  const artifact = catalog.entries[0].artifacts[1];
  catalog.entries[0].artifacts[0].externalData = structuredClone(artifact.externalData);
  catalog.entries[0].artifacts[0].externalData[0].sha256 = hex("9");
  assert.throws(() => assertCatalogSemantics(catalog), /declared twice with different bytes/);
});

test("path uniqueness: duplicate entry ids are rejected", () => {
  const catalog = { entries: [entry(), entry()] };
  assert.throws(() => assertCatalogSemantics(catalog), /duplicate entry id/);
});

test("path uniqueness: an empty catalog is rejected, not silently accepted", () => {
  assert.throws(() => assertCatalogSemantics({ entries: [] }), /entries must be a non-empty array/);
});
