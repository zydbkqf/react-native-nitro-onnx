// Checks the L1 capability declaration against the asset manifest.
//
// Four checks, each catching a different way the mapping drifts away from the
// files on disk:
//
//   1. forward   every unit a dimension names exists in assets-manifest.json
//   2. reverse   every asset unit that can affect a public capability is named
//                by at least one dimension, or listed in `unreferencedUnits`
//                with a reason (an orphan asset is loaded and unusable)
//   3. pending   a unit declared as pending must NOT be in the tree yet; if it
//                is, the declaration is stale and the unit has to be promoted
//                into `dimensions`
//   4. degrade   every pending entry carries a kind and a reason long enough to
//                be actionable, and no dimension is both declared and pending
//
// The status of a dimension is aggregated from its units, never stored. The
// golden table in capability-aggregation-golden.json is the spec of that
// aggregation, so the JS reference here and the C++ runtime cannot drift.

import { digestOf } from "./jcs.mjs";

export const CAPABILITY_MANIFEST_VERSION = 1;
export const AGGREGATION_GOLDEN_VERSION = 1;

/** Dimensions each component is allowed to declare. Empty means the component
 * does not depend on asset units at all and must not appear in the file. */
export const DIMENSIONS_BY_COMPONENT = {
  tokenizer: ["tokenize"],
  segment: ["segment"],
  keyword: ["extract"],
  spell: ["check", "suggest"],
  lid: ["detect"],
  inflector: ["analyze", "generate", "paradigm"],
  // No unit: the three artifact paths arrive at load(), so the dimension can
  // only be reported as host-supplied - the same shape as `lid`.
  rewrite: ["rewrite"],
};

/** The UdFeature names the inflector speaks (P2-gaps §9.2). Kept in step with
 * `interface UdFeatures` by tests/capability_features_test.mjs, which parses the
 * spec; a name that exists on one side only would be declared and unreachable. */
export const UD_FEATURES = [
  "Animacy", "Aspect", "Case", "Definite", "Degree", "Gender", "Mood", "Number",
  "NumType", "Person", "Polarity", "Poss", "PronType", "Reflex", "Tense",
  "Variant", "VerbForm", "Voice",
];

export const PENDING_KINDS = [
  // the unit will be added to the tree later; absence is expected today
  "unit-absent",
  // source or file-level licence unresolved: may never become a unit
  "data-undecided",
  // the capability itself is not implemented yet
  "not-implemented",
  // the data is supplied by the host (ModelPath), so there is no unit at all
  "host-supplied",
];

/** Kinds whose units, when present, must be empty today. */
const PENDING_KINDS_WITH_UNITS = new Set(["unit-absent", "data-undecided"]);

const UNIT_ID = /^[a-z0-9]+(-[a-z0-9]+)*$/;
const LANGUAGE = /^[a-z]{2,3}$/;
const MIN_REASON = 24;

/** Severity order: a broken file outranks a missing verification. */
const VERIFICATION_SEVERITY = {
  "failed-permanent": 3,
  "failed-retryable": 2,
  unverified: 1,
  verified: 0,
};

export class CapabilityError extends Error {
  constructor(message) {
    super(message);
    this.name = "CapabilityError";
  }
}

/**
 * Structural checks the JSON Schema cannot express: enum-by-component,
 * duplicate languages, conflicting dimension entries.
 * @param {any} manifest
 */
export function assertManifestSemantics(manifest) {
  const seenComponents = new Set();
  for (const [index, component] of manifest.components.entries()) {
    const where = `components[${index}]`;
    const allowed = DIMENSIONS_BY_COMPONENT[component.component];
    if (!allowed) {
      throw new CapabilityError(`${where}: unknown component "${component.component}"`);
    }
    if (seenComponents.has(component.component)) {
      throw new CapabilityError(`${where}: duplicate component "${component.component}"`);
    }
    seenComponents.add(component.component);

    const seenLanguages = new Set();
    for (const [langIndex, entry] of component.languages.entries()) {
      const langWhere = `${where}.languages[${langIndex}]`;
      if (!LANGUAGE.test(entry.language)) {
        throw new CapabilityError(`${langWhere}: "${entry.language}" is not a lowercase ISO 639 code`);
      }
      if (seenLanguages.has(entry.language)) {
        throw new CapabilityError(`${langWhere}: duplicate language "${entry.language}"`);
      }
      seenLanguages.add(entry.language);
      if (!entry.dimensions && !entry.pending) {
        throw new CapabilityError(`${langWhere}: declares neither dimensions nor pending`);
      }
      for (const [dimension, units] of Object.entries(entry.dimensions ?? {})) {
        if (!allowed.includes(dimension)) {
          throw new CapabilityError(
            `${langWhere}.dimensions: "${dimension}" is not a ${component.component} dimension (${allowed.join(", ")})`,
          );
        }
        for (const unit of units) {
          if (!UNIT_ID.test(unit)) {
            throw new CapabilityError(`${langWhere}.dimensions.${dimension}: "${unit}" is not a unit id`);
          }
        }
      }
      // `features` is only meaningful for the inflector: it answers "which
      // grammatical features participate in a working path". Declaring features
      // for a dimension the language does not ship would promise a path that does
      // not exist, so the check runs against `dimensions`, not against the enum.
      if (entry.features !== undefined) {
        if (component.component !== "inflector") {
          throw new CapabilityError(`${langWhere}.features: only the inflector declares morphological features`);
        }
        for (const [dimension, features] of Object.entries(entry.features)) {
          if (!allowed.includes(dimension)) {
            throw new CapabilityError(`${langWhere}.features: "${dimension}" is not a dimension`);
          }
          if (!(entry.dimensions ?? {})[dimension]) {
            throw new CapabilityError(
              `${langWhere}.features.${dimension}: claimed for a dimension this language does not declare`,
            );
          }
          const seenFeatures = new Set();
          for (const feature of features) {
            if (!UD_FEATURES.includes(feature)) {
              throw new CapabilityError(`${langWhere}.features.${dimension}: "${feature}" is not a UdFeature`);
            }
            if (seenFeatures.has(feature)) {
              throw new CapabilityError(`${langWhere}.features.${dimension}: duplicate feature "${feature}"`);
            }
            seenFeatures.add(feature);
          }
        }
      }

      const seenPendingDimensions = new Set();
      for (const [pendingIndex, pending] of (entry.pending ?? []).entries()) {
        const pendingWhere = `${langWhere}.pending[${pendingIndex}]`;
        if (seenPendingDimensions.has(pending.dimension)) {
          throw new CapabilityError(
            `${pendingWhere}: duplicate pending dimension "${pending.dimension}"`,
          );
        }
        seenPendingDimensions.add(pending.dimension);
        if (!allowed.includes(pending.dimension)) {
          throw new CapabilityError(
            `${pendingWhere}: "${pending.dimension}" is not a ${component.component} dimension`,
          );
        }
        if (entry.dimensions?.[pending.dimension]) {
          throw new CapabilityError(
            `${pendingWhere}: dimension "${pending.dimension}" is declared both in dimensions and in pending`,
          );
        }
        if (!PENDING_KINDS.includes(pending.kind)) {
          throw new CapabilityError(`${pendingWhere}: unknown kind "${pending.kind}"`);
        }
        if (typeof pending.reason !== "string" || pending.reason.length < MIN_REASON) {
          throw new CapabilityError(`${pendingWhere}: reason must be at least ${MIN_REASON} characters`);
        }
        const units = pending.units ?? [];
        if (PENDING_KINDS_WITH_UNITS.has(pending.kind) && units.length === 0) {
          throw new CapabilityError(`${pendingWhere}: kind "${pending.kind}" must name the units it waits for`);
        }
        if (!PENDING_KINDS_WITH_UNITS.has(pending.kind) && units.length > 0) {
          throw new CapabilityError(
            `${pendingWhere}: kind "${pending.kind}" has no unit, so it must not list any`,
          );
        }
        for (const unit of units) {
          if (!UNIT_ID.test(unit)) {
            throw new CapabilityError(`${pendingWhere}: "${unit}" is not a unit id`);
          }
        }
      }
    }
  }
}

/**
 * All unit ids a dimension actually aggregates over. Pending entries are
 * excluded on purpose: a dimension whose units are still pending has no state
 * to aggregate, and pretending otherwise would report `verified`.
 * @param {any} manifest
 */
export function referencedUnits(manifest) {
  const units = new Set();
  for (const component of manifest.components) {
    for (const entry of component.languages) {
      for (const list of Object.values(entry.dimensions ?? {})) {
        for (const unit of list) units.add(unit);
      }
    }
  }
  return units;
}

/** @param {any} manifest */
export function pendingUnits(manifest) {
  const units = new Set();
  for (const component of manifest.components) {
    for (const entry of component.languages) {
      for (const pending of entry.pending ?? []) {
        for (const unit of pending.units ?? []) units.add(unit);
      }
    }
  }
  return units;
}

/**
 * The four checks. Returns human-readable problems instead of throwing, so one
 * run reports all of them.
 * @param {{manifest: any, assetsManifest: any}} input
 * @returns {string[]}
 */
export function checkCapabilityManifest({ manifest, assetsManifest }) {
  const problems = [];
  const known = new Set(assetsManifest.units.map((unit) => unit.unit));
  const referenced = referencedUnits(manifest);
  const pending = pendingUnits(manifest);

  for (const unit of referenced) {
    if (!known.has(unit)) {
      problems.push(`forward: dimension references "${unit}", which assets-manifest.json does not contain`);
    }
  }

  const whitelist = new Map();
  for (const entry of manifest.unreferencedUnits ?? []) {
    if (typeof entry.reason !== "string" || entry.reason.length < MIN_REASON) {
      problems.push(`reverse: unreferencedUnits["${entry.unit}"] needs a reason of ${MIN_REASON}+ characters`);
    }
    if (!UNIT_ID.test(entry.unit)) {
      problems.push(`reverse: unreferencedUnits["${entry.unit}"] is not a unit id`);
    }
    if (!known.has(entry.unit)) {
      problems.push(`reverse: unreferencedUnits names "${entry.unit}", which assets-manifest.json does not contain`);
    }
    if (referenced.has(entry.unit)) {
      problems.push(`reverse: "${entry.unit}" is both referenced and listed as unreferenced`);
    }
    whitelist.set(entry.unit, entry.reason);
  }

  for (const unit of known) {
    if (!referenced.has(unit) && !whitelist.has(unit)) {
      problems.push(`reverse: asset unit "${unit}" serves no dimension and has no unreferencedUnits entry`);
    }
  }

  for (const unit of pending) {
    if (known.has(unit)) {
      problems.push(`pending: "${unit}" is declared as pending but already exists; move it into dimensions`);
    }
  }

  if (referenced.size === 0) {
    problems.push("degrade: no dimension references a unit at all, which means nothing is checked");
  }

  return problems;
}

/**
 * Aggregates one dimension from its unit states. This is the reference
 * implementation of the rule the runtime also applies.
 * @param {{unit: string, availability: "enabled"|"disabled", verification: keyof typeof VERIFICATION_SEVERITY}[]} units
 */
export function aggregateDimension(units) {
  if (!Array.isArray(units) || units.length === 0) {
    throw new CapabilityError("aggregateDimension: a dimension needs at least one unit");
  }
  let availability = "enabled";
  let verification = "verified";
  let errorUnit = null;
  for (const unit of units) {
    if (unit.availability === "disabled") availability = "disabled";
    const severity = VERIFICATION_SEVERITY[unit.verification];
    if (severity === undefined) {
      throw new CapabilityError(`aggregateDimension: unknown verification "${unit.verification}"`);
    }
    if (severity > VERIFICATION_SEVERITY[verification]) {
      verification = unit.verification;
      // Every failed-* state must name the unit that caused it: the caller's
      // first question after a failure is "which file".
      errorUnit = unit.verification.startsWith("failed-") ? unit.unit : null;
    }
  }
  return { availability, verification, errorUnit };
}

/**
 * Runs the golden table through the reference aggregator.
 * @param {any} golden
 * @returns {string[]}
 */
export function checkAggregationGolden(golden) {
  const problems = [];
  if (golden.aggregationGoldenVersion !== AGGREGATION_GOLDEN_VERSION) {
    problems.push(
      `golden: aggregationGoldenVersion ${golden.aggregationGoldenVersion} != ${AGGREGATION_GOLDEN_VERSION}`,
    );
  }
  const names = new Set();
  for (const testCase of golden.cases) {
    if (names.has(testCase.name)) problems.push(`golden: duplicate case name "${testCase.name}"`);
    names.add(testCase.name);
    const actual = aggregateDimension(testCase.units);
    const expected = testCase.expect;
    for (const key of ["availability", "verification", "errorUnit"]) {
      if (actual[key] !== expected[key]) {
        problems.push(`golden: "${testCase.name}" expects ${key}=${expected[key]}, got ${actual[key]}`);
      }
    }
  }
  return problems;
}

/**
 * One-line summary for the CLI, plus a digest so the CI log pins the exact
 * declaration that was checked.
 * @param {any} manifest
 */
export function summarize(manifest) {
  const units = referencedUnits(manifest);
  let languages = 0;
  let dimensions = 0;
  let pending = 0;
  for (const component of manifest.components) {
    languages += component.languages.length;
    for (const entry of component.languages) {
      dimensions += Object.keys(entry.dimensions ?? {}).length;
      pending += (entry.pending ?? []).length;
    }
  }
  return {
    components: manifest.components.length,
    languages,
    dimensions,
    pending,
    units: units.size,
    digest: digestOfManifest(manifest),
  };
}

/** @param {any} manifest */
export function digestOfManifest(manifest) {
  return digestOf(manifest);
}
