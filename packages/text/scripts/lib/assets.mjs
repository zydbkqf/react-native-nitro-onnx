// Builds `assets/assets-manifest.json` from the hand-written source list.
//
// The generator owns every derived value: sha256, byte counts, ordering and the
// manifest digest. The source file owns only facts a person must verify -
// upstream URL, version, licence, which files belong to a unit - because those
// are the fields no script can check and no hash can prove.

import { createHash } from "node:crypto";
import { canonicalize, digestOf } from "./jcs.mjs";

export const MANIFEST_SCHEMA_VERSION = 1;
export const ASSETS_DIGEST_VERSION = 1;

const UNIT_ID = /^[a-z0-9]+(-[a-z0-9]+)*$/;

export class AssetsError extends Error {
  constructor(message) {
    super(message);
    this.name = "AssetsError";
  }
}

/**
 * Package-relative POSIX path, no escape, no absolute, no empty segment.
 * The platform layer joins this onto the bundle root, so a `..` here would
 * become a read outside the bundle on one of the three platforms.
 * @param {string} path
 * @param {string} where
 */
export function assertSafePath(path, where) {
  if (typeof path !== "string" || path.length === 0) {
    throw new AssetsError(`${where}: path must be a non-empty string`);
  }
  if (path.startsWith("/") || /^[A-Za-z]:/.test(path)) {
    throw new AssetsError(`${where}: "${path}" must be package-relative, not absolute`);
  }
  const segments = path.split("/");
  if (segments.some((segment) => segment === "" || segment === "." || segment === "..")) {
    throw new AssetsError(`${where}: "${path}" contains an empty, "." or ".." segment`);
  }
  if (path.includes("\\")) {
    throw new AssetsError(`${where}: "${path}" must use POSIX separators`);
  }
}

/** @param {Buffer|string} bytes */
export function sha256Hex(bytes) {
  return createHash("sha256").update(bytes).digest("hex");
}

/**
 * Validates the source document's shape. Kept here rather than in a third JSON
 * Schema file: every check below carries a message a person can act on, which a
 * generic schema violation does not.
 * @param {unknown} sources
 */
export function assertSourcesShape(sources) {
  if (sources === null || typeof sources !== "object" || Array.isArray(sources)) {
    throw new AssetsError("assets-sources.json must be an object");
  }
  if (sources.version !== 1) {
    throw new AssetsError(`assets-sources.json: version must be 1, got ${JSON.stringify(sources.version)}`);
  }
  if (!Array.isArray(sources.units) || sources.units.length === 0) {
    throw new AssetsError("assets-sources.json: units must be a non-empty array");
  }
  const ids = new Set();
  for (const [index, unit] of sources.units.entries()) {
    const where = `units[${index}]`;
    if (!UNIT_ID.test(unit.unit ?? "")) {
      throw new AssetsError(`${where}: unit id "${unit.unit}" is not kebab-case`);
    }
    if (ids.has(unit.unit)) throw new AssetsError(`${where}: duplicate unit id "${unit.unit}"`);
    ids.add(unit.unit);
    if (!Array.isArray(unit.files) || unit.files.length === 0) {
      throw new AssetsError(`${where} (${unit.unit}): files must be non-empty`);
    }
    for (const [fileIndex, file] of unit.files.entries()) {
      assertSafePath(file, `${where}.files[${fileIndex}]`);
    }
    if (!unit.license || typeof unit.license !== "object") {
      throw new AssetsError(`${where} (${unit.unit}): license is required`);
    }
    assertSafePath(unit.license.textPath, `${where}.license.textPath`);
    if (unit.license.redistribution === "allowed-with-notice" && !unit.license.notice) {
      throw new AssetsError(`${where} (${unit.unit}): redistribution allows-with-notice needs a notice`);
    }
    if (typeof unit.sourceUrl !== "string" || !unit.sourceUrl.startsWith("https://")) {
      throw new AssetsError(`${where} (${unit.unit}): sourceUrl must be an https URL`);
    }
    if (typeof unit.sourceVersion !== "string" || /latest|master|main/i.test(unit.sourceVersion)) {
      throw new AssetsError(
        `${where} (${unit.unit}): sourceVersion must pin a tag, release or commit, not "${unit.sourceVersion}"`,
      );
    }
    if (unit.attributes !== undefined && (typeof unit.attributes !== "object" || Array.isArray(unit.attributes))) {
      throw new AssetsError(`${where} (${unit.unit}): attributes must be an object`);
    }
  }
}

/**
 * @param {{ sources: any, rootDir: string, fs: typeof import("node:fs"), path: typeof import("node:path") }} input
 * @returns {{ manifest: any, totalBytes: number }}
 */
export function buildManifest({ sources, rootDir, fs, path }) {
  assertSourcesShape(sources);

  const seenPaths = new Map();
  const units = [];

  for (const unit of sources.units) {
    const files = [];
    for (const relative of unit.files) {
      const previous = seenPaths.get(relative);
      if (previous !== undefined) {
        // Two units claiming one file means it is packaged twice and can be
        // switched off from one place while still loading from the other.
        throw new AssetsError(`"${relative}" is listed by both ${previous} and ${unit.unit}`);
      }
      seenPaths.set(relative, unit.unit);

      const absolute = path.join(rootDir, relative);
      if (!fs.existsSync(absolute)) {
        throw new AssetsError(`${unit.unit}: "${relative}" does not exist under ${rootDir}`);
      }
      const bytes = fs.readFileSync(absolute);
      if (bytes.length === 0) throw new AssetsError(`${unit.unit}: "${relative}" is empty`);
      files.push({ path: relative, sha256: sha256Hex(bytes), bytes: bytes.length });
    }

    const licenseText = path.join(rootDir, unit.license.textPath);
    if (!fs.existsSync(licenseText)) {
      // A licence we cannot show is a licence we cannot claim.
      throw new AssetsError(`${unit.unit}: licence text "${unit.license.textPath}" is missing`);
    }

    files.sort((a, b) => (a.path < b.path ? -1 : a.path > b.path ? 1 : 0));

    const entry = {
      unit: unit.unit,
      component: unit.component,
      languages: [...unit.languages].sort(),
      attributes: unit.attributes ?? {},
      files,
      license: {
        name: unit.license.name,
        textPath: unit.license.textPath,
        redistribution: unit.license.redistribution,
      },
      sourceUrl: unit.sourceUrl,
      sourceVersion: unit.sourceVersion,
    };
    if (unit.license.notice !== undefined) entry.license.notice = unit.license.notice;
    if (unit.derivation !== undefined) entry.derivation = unit.derivation;
    units.push(entry);
  }

  units.sort((a, b) => (a.unit < b.unit ? -1 : a.unit > b.unit ? 1 : 0));

  const manifest = {
    schemaVersion: MANIFEST_SCHEMA_VERSION,
    assetsManifestDigestVersion: ASSETS_DIGEST_VERSION,
    units,
  };
  manifest.assetsManifestDigest = manifestDigest(manifest);

  const totalBytes = units.reduce(
    (sum, unit) => sum + unit.files.reduce((inner, file) => inner + file.bytes, 0),
    0,
  );
  return { manifest, totalBytes };
}

/**
 * Digest of the manifest as it will be read at runtime: the whole document
 * including licences and source URLs, minus the digest field itself. A licence
 * edit changes the legal identity of the release, so it must change the digest.
 * @param {any} manifest
 */
export function manifestDigest(manifest) {
  const { assetsManifestDigest, ...rest } = manifest;
  void assetsManifestDigest;
  return digestOf(rest);
}

/**
 * Two independent comparisons:
 *   1. the stored digest must match the stored content (catches hand edits),
 *   2. the content must match a fresh build (catches a source change that was
 *      never regenerated).
 * @param {{ stored: any, expected: any }} input
 * @returns {string[]} problems; empty means up to date
 */
export function checkManifest({ stored, expected }) {
  const problems = [];
  const digest = manifestDigest(stored);
  if (digest !== stored.assetsManifestDigest) {
    problems.push(
      `assetsManifestDigest is ${stored.assetsManifestDigest}, but the file's own content hashes to ${digest}`,
    );
  }
  if (canonicalize(stored) !== canonicalize(expected)) {
    problems.push("assets-manifest.json is stale: rebuild it from assets-sources.json");
  }
  return problems;
}