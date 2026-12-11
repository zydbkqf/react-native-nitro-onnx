// The feature names in the capability declaration and in the spec must be the
// same set (P2-gaps §9.2 / §9.5).
//
// The manifest says "these features take part in a path that works". The spec's
// `UdFeatures` is what a caller can actually read out of an analysis. If the two
// diverge, the report advertises a name no analysis ever carries, or an analysis
// carries a name the report denies — both are silent from the outside, which is
// why this is checked here instead of being left to review.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import { UD_FEATURES, assertManifestSemantics } from "../scripts/lib/capability.mjs";

const specUrl = new URL("../src/specs/OnnxText.nitro.ts", import.meta.url);

/** Field names of `interface UdFeatures`, in declaration order. */
function readSpecFeatures() {
  const source = readFileSync(specUrl, "utf8");
  const start = source.indexOf("export interface UdFeatures {");
  assert.ok(start >= 0, "the spec no longer declares UdFeatures");
  const end = source.indexOf("\n}", start);
  assert.ok(end > start, "UdFeatures is not closed where expected");
  const body = source.slice(start, end);
  const names = [];
  for (const line of body.split("\n")) {
    const match = /^\s*([A-Za-z]+)\?:/.exec(line);
    if (match != null) names.push(match[1]);
  }
  return names;
}

test("UD_FEATURES matches the spec's UdFeatures", () => {
  const spec = readSpecFeatures();
  assert.equal(spec.length, 18, `parsed ${spec.length} feature names from the spec`);
  assert.deepEqual([...UD_FEATURES].sort(), [...spec].sort());
});

test("UD_FEATURES has no duplicate", () => {
  assert.equal(new Set(UD_FEATURES).size, UD_FEATURES.length);
});

test("the shipped manifest only claims features that exist", () => {
  const manifest = JSON.parse(readFileSync(new URL("../assets/capability-manifest.json", import.meta.url), "utf8"));
  assertManifestSemantics(manifest);
  for (const component of manifest.components) {
    for (const language of component.languages) {
      for (const [dimension, features] of Object.entries(language.features ?? {})) {
        assert.ok(
          (language.dimensions ?? {})[dimension] !== undefined,
          `${component.component}/${language.language}: features for undeclared ${dimension}`,
        );
        for (const feature of features) {
          assert.ok(UD_FEATURES.includes(feature), `${feature} is not a UdFeature`);
        }
      }
    }
  }
});