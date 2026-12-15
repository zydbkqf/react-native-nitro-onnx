// The capability manifest records which asset unit serves which capability
// dimension; the semantic rules behind that mapping (unknown/duplicate
// component, allowed dimension, unit reference) are enforced by
// assertManifestSemantics(). These tests concentrate on the ways the mapping
// can lie: an unknown unit, an orphaned unit, a unit that already landed but
// is still declared pending, and an aggregation that quietly reports
// verified while one file is broken.

import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";

import {
  aggregateDimension,
  assertManifestSemantics,
  checkAggregationGolden,
  checkCapabilityManifest,
  referencedUnits,
  summarize,
} from "../scripts/lib/capability.mjs";
import { readJsonFile } from "../scripts/lib/jcs.mjs";
import { validate } from "../scripts/lib/schema.mjs";

const packageDir = path.resolve(import.meta.dirname, "..");
const schema = readJsonFile(fs, path.join(packageDir, "assets/schema/capability-manifest.schema.json")).value;
const manifest = readJsonFile(fs, path.join(packageDir, "assets/capability-manifest.json")).value;
const assetsManifest = readJsonFile(fs, path.join(packageDir, "assets/assets-manifest.json")).value;
const golden = readJsonFile(fs, path.join(packageDir, "assets/capability-aggregation-golden.json")).value;

const reasons = "许可证或上游来源尚未核实，所以这一条只登记缺口，不宣称能力可用";

function clone(value) {
  return JSON.parse(JSON.stringify(value));
}

/** The real manifest minus every unit reference, so a test can build its own. */
function emptyManifest() {
  return {
    capabilityManifestVersion: 1,
    components: [{ component: "tokenizer", languages: [{ language: "zh", dimensions: { tokenize: [] } }] }],
  };
}

function withUnits(units) {
  const doc = emptyManifest();
  doc.components[0].languages[0].dimensions.tokenize = units;
  return doc;
}

const assetsWith = (...units) => ({ units: units.map((unit) => ({ unit })) });

test("the real manifest validates against its schema", () => {
  assert.deepEqual(validate(schema, manifest, "capability-manifest.json"), []);
});

test("the real manifest passes all four checks", () => {
  assert.deepEqual(checkCapabilityManifest({ manifest, assetsManifest }), []);
});

function pendingEntries(doc) {
  const out = [];
  for (const component of doc.components) {
    for (const language of component.languages) {
      for (const entry of language.pending ?? []) out.push(entry);
    }
  }
  return out;
}

test("the real manifest keeps a wired unit and at least one pending dimension", () => {
  assert.ok(referencedUnits(manifest).size > 0);
  // Pending entries are host-supplied or not-implemented, so they carry no
  // unit list; the invariant worth pinning is that a pending dimension exists,
  // not that some pending entry still promises a unit we will ship later.
  assert.ok(pendingEntries(manifest).length > 0);
});

test("unknown component is rejected", () => {
  const doc = clone(manifest);
  doc.components[0].component = "translator";
  assert.throws(() => assertManifestSemantics(doc), /unknown component "translator"/);
});

test("a dimension outside the component's set is rejected", () => {
  const doc = emptyManifest();
  doc.components[0].languages[0].dimensions = { generate: ["dict-jieba"] };
  assert.throws(() => assertManifestSemantics(doc), /is not a tokenizer dimension/);
});

test("duplicate languages are rejected", () => {
  const doc = clone(manifest);
  doc.components[0].languages.push({ language: "zh", dimensions: { tokenize: ["dict-jieba"] } });
  assert.throws(() => assertManifestSemantics(doc), /duplicate language "zh"/);
});

test("a dimension declared both as available and as pending is rejected", () => {
  const doc = emptyManifest();
  doc.components[0].languages[0].pending = [
    { dimension: "tokenize", kind: "unit-absent", units: ["dict-zh-aux"], reason: reasons },
  ];
  assert.throws(() => assertManifestSemantics(doc), /declared both in dimensions and in pending/);
});

test("pending unit-absent without a unit id is rejected", () => {
  const doc = emptyManifest();
  doc.components[0].languages[0].dimensions = undefined;
  doc.components[0].languages[0].pending = [{ dimension: "tokenize", kind: "unit-absent", reason: reasons }];
  assert.throws(() => assertManifestSemantics(doc), /must name the units it waits for/);
});

test("host-supplied pending entry must not name a unit", () => {
  const doc = emptyManifest();
  doc.components[0].languages[0].dimensions = undefined;
  doc.components[0].languages[0].pending = [
    { dimension: "tokenize", kind: "host-supplied", units: ["lid"], reason: reasons },
  ];
  assert.throws(() => assertManifestSemantics(doc), /must not list any/);
});

test("the same pending dimension declared twice is rejected", () => {
  const doc = emptyManifest();
  doc.components[0].languages[0].dimensions = undefined;
  doc.components[0].languages[0].pending = [
    { dimension: "tokenize", kind: "not-implemented", reason: reasons },
    { dimension: "tokenize", kind: "not-implemented", reason: reasons },
  ];
  assert.throws(() => assertManifestSemantics(doc), /duplicate pending dimension "tokenize"/);
});

test("a reason too short to act on is rejected", () => {
  const doc = emptyManifest();
  doc.components[0].languages[0].dimensions = undefined;
  doc.components[0].languages[0].pending = [{ dimension: "tokenize", kind: "not-implemented", reason: "todo" }];
  assert.throws(() => assertManifestSemantics(doc), /at least 24 characters/);
});

test("forward check: a unit nobody ships is reported", () => {
  const problems = checkCapabilityManifest({
    manifest: withUnits(["dict-ghost"]),
    assetsManifest: assetsWith("dict-jieba"),
  });
  assert.ok(problems.some((line) => line.includes('references "dict-ghost"')));
});

test("reverse check: an orphan asset is reported", () => {
  const problems = checkCapabilityManifest({
    manifest: withUnits(["dict-jieba"]),
    assetsManifest: assetsWith("dict-jieba", "dict-orphan"),
  });
  assert.ok(problems.some((line) => line.includes('"dict-orphan" serves no dimension')));
});

test("reverse check: the whitelist silences an orphan, and needs a reason", () => {
  const doc = withUnits(["dict-jieba"]);
  doc.unreferencedUnits = [{ unit: "dict-orphan", reason: reasons }];
  const problems = checkCapabilityManifest({ manifest: doc, assetsManifest: assetsWith("dict-jieba", "dict-orphan") });
  assert.deepEqual(problems, []);

  doc.unreferencedUnits[0].reason = "short";
  const again = checkCapabilityManifest({ manifest: doc, assetsManifest: assetsWith("dict-jieba", "dict-orphan") });
  assert.ok(again.some((line) => line.includes("needs a reason")));
});

test("reverse check: whitelisting a unit that does not exist is reported", () => {
  const doc = withUnits(["dict-jieba"]);
  doc.unreferencedUnits = [{ unit: "dict-ghost", reason: reasons }];
  const problems = checkCapabilityManifest({ manifest: doc, assetsManifest: assetsWith("dict-jieba") });
  assert.ok(problems.some((line) => line.includes('names "dict-ghost"')));
});

test("pending check: a unit that already landed must be promoted", () => {
  const doc = withUnits(["dict-jieba"]);
  doc.components.push({
    component: "keyword",
    languages: [
      {
        language: "zh",
        pending: [{ dimension: "extract", kind: "unit-absent", units: ["dict-zh-aux"], reason: reasons }],
      },
    ],
  });
  const problems = checkCapabilityManifest({
    manifest: doc,
    assetsManifest: assetsWith("dict-jieba", "dict-zh-aux"),
  });
  assert.ok(problems.some((line) => line.includes('"dict-zh-aux" is declared as pending but already exists')));
});

test("degrade check: an empty unit list cannot hide behind the schema", () => {
  const doc = emptyManifest();
  doc.components[0].languages[0].dimensions = { tokenize: [] };
  const errors = validate(schema, doc, "capability-manifest.json");
  assert.ok(errors.some((line) => line.includes("needs at least 1 item")));
});

test("aggregation: disabled wins over any verification state", () => {
  const result = aggregateDimension([
    { unit: "a", availability: "disabled", verification: "verified" },
    { unit: "b", availability: "enabled", verification: "failed-permanent" },
  ]);
  assert.deepEqual(result, { availability: "disabled", verification: "failed-permanent", errorUnit: "b" });
});

test("aggregation: only failed states name a unit", () => {
  const result = aggregateDimension([
    { unit: "a", availability: "enabled", verification: "unverified" },
    { unit: "b", availability: "enabled", verification: "verified" },
  ]);
  assert.deepEqual(result, { availability: "enabled", verification: "unverified", errorUnit: null });
});

test("aggregation: no units is an error, not a vacuous verified", () => {
  assert.throws(() => aggregateDimension([]), /at least one unit/);
});

test("aggregation: the golden table matches the reference implementation", () => {
  assert.deepEqual(checkAggregationGolden(golden), []);
});

test("aggregation: a stale golden expectation is caught", () => {
  const broken = clone(golden);
  broken.cases[0].expect.availability = "disabled";
  const problems = checkAggregationGolden(broken);
  assert.ok(problems.some((line) => line.includes("expects availability=disabled")));
});

test("summary counts what the CI log claims", () => {
  const summary = summarize(manifest);
  assert.equal(summary.components, manifest.components.length);
  assert.equal(summary.units, referencedUnits(manifest).size);
  assert.equal(summary.digest.length, 64);
});

// The packaging decision (v0.21) is a contract, not a preference: only the
// Chinese and English core ships. Without this test the manifest drifts back to
// listing dict-de as "coming soon" the first time someone reopens the question,
// and the npm tarball grows 5MB with nobody noticing until a release.
const SHIPPED_UNITS = new Set(["dict-jieba", "dict-zh-stopwords", "dict-zh-confusion", "dict-zh-pinyin", "dict-spell-en", "paradigm-en"]);

test("packaging: every unit the manifest can ever await is one we intend to ship", () => {
  const named = new Set();
  for (const component of manifest.components) {
    for (const language of component.languages) {
      for (const units of Object.values(language.dimensions ?? {})) for (const unit of units) named.add(unit);
      for (const entry of language.pending ?? []) for (const unit of entry.units ?? []) named.add(unit);
    }
  }
  for (const unit of new Set(referencedUnits(manifest))) named.add(unit);
  // `unit`, not `id`: the schema names this field after what it is. The bug
  // this line had (reading `unit.id`) added `undefined` and passed only because
  // no manifest had ever used the list.
  for (const entry of manifest.unreferencedUnits ?? []) named.add(entry.unit);

  const strays = [...named].filter((unit) => !SHIPPED_UNITS.has(unit)).sort();
  assert.deepEqual(strays, [], `unit(s) outside the shipped set: ${strays.join(", ")}`);
});

test("packaging: a language we do not ship is not-implemented, never host-supplied without a loader", () => {
  const inflector = manifest.components.find((component) => component.component === "inflector");
  for (const language of inflector.languages) {
    for (const entry of language.pending ?? []) {
      if (language.language === "en") continue;
      assert.equal(
        entry.kind,
        "not-implemented",
        `${language.language}/${entry.dimension} claims ${entry.kind}, but there is no host asset entry point yet`,
      );
      assert.equal(entry.units, undefined, `${language.language}/${entry.dimension} must not list units`);
    }
  }
});

// Feature lists were added when the inflector landed. The dangerous cases are
// all "claims a path that does not exist", so each rejection below is a way a
// caller could be told to try something that throws.
test("features outside the inflector are rejected", () => {
  const doc = emptyManifest();
  doc.components[0].languages[0].features = { tokenize: ["Number"] };
  assert.throws(() => assertManifestSemantics(doc), /only the inflector declares morphological features/);
});

test("features for a dimension the language does not declare are rejected", () => {
  const doc = clone(manifest);
  const inflector = doc.components.find((component) => component.component === "inflector");
  // en now declares paradigm, so the negative case needs a language that does not.
  const es = inflector.languages.find((language) => language.language === "es");
  es.features = { paradigm: ["Number"] };
  assert.throws(() => assertManifestSemantics(doc), /claimed for a dimension this language does not declare/);
});

test("a feature name outside UdFeatures is rejected", () => {
  const doc = clone(manifest);
  const inflector = doc.components.find((component) => component.component === "inflector");
  inflector.languages.find((language) => language.language === "en").features.analyze.push("Tensee");
  assert.throws(() => assertManifestSemantics(doc), /"Tensee" is not a UdFeature/);
});

test("a duplicated feature is rejected", () => {
  const doc = clone(manifest);
  const inflector = doc.components.find((component) => component.component === "inflector");
  inflector.languages.find((language) => language.language === "en").features.analyze.push("Degree");
  assert.throws(() => assertManifestSemantics(doc), /duplicate feature "Degree"/);
});

test("the schema rejects a feature name that is not capitalised like a UD feature", () => {
  const doc = clone(manifest);
  const inflector = doc.components.find((component) => component.component === "inflector");
  inflector.languages.find((language) => language.language === "en").features.analyze = ["number"];
  assert.notDeepEqual(validate(schema, doc, "capability-manifest.json"), []);
});
