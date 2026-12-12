// Builds and checks the packaging expectation, and verifies an unpacked
// artifact against it.
//
// The direction of the comparison matters more than the code: expected-assets.json
// is derived from assets-manifest.json + assets/build-config.json, before anything
// is built, and the verifier compares the artifact to it. Scanning an artifact
// first and calling the result "expected" would make every packaging mistake pass
// by definition - that is the one design this file must not drift into.

import { AssetsError, assertSafePath, sha256Hex } from "./assets.mjs";
import { canonicalize } from "./jcs.mjs";

export const EXPECTED_SCHEMA_VERSION = 1;

const UNIT_ID = /^[a-z0-9]+(-[a-z0-9]+)*$/;

/**
 * @param {any} config
 * @param {string} variant
 */
function variantOf(config, variant) {
  const entry = config.variants?.[variant];
  if (entry === undefined) {
    throw new AssetsError(
      `build-config: variant "${variant}" is not declared (known: ${Object.keys(config.variants ?? {}).join(", ") || "none"})`,
    );
  }
  return entry;
}

/**
 * @param {any} config
 * @returns {string[]}
 */
export function platformNames(config) {
  const names = Object.keys(config.platforms ?? {});
  if (names.length === 0) throw new AssetsError("build-config: no platforms declared");
  return names.sort();
}

/**
 * Derives the expected file set for one variant across every declared platform.
 *
 * @param {{
 *   manifest: any,
 *   sources: any,
 *   config: any,
 *   variant: string,
 *   assetsDir: string,
 *   fs: typeof import("node:fs"),
 *   path: typeof import("node:path"),
 * }} input
 */
export function buildExpectedAssets({ manifest, sources, config, variant, assetsDir, fs, path }) {
  const entry = variantOf(config, variant);
  const disabled = new Set(entry.disabledUnits ?? []);
  for (const unit of disabled) {
    if (!UNIT_ID.test(unit)) throw new AssetsError(`build-config: "${unit}" is not a kebab-case unit id`);
  }

  const known = new Set((sources.units ?? []).map((unit) => unit.unit));
  for (const unit of disabled) {
    if (!known.has(unit)) {
      throw new AssetsError(`build-config: variant "${variant}" disables unknown unit "${unit}"`);
    }
    if (!manifest.units.some((candidate) => candidate.unit === unit)) {
      // Disabling a unit the manifest never included is a no-op that reads like a
      // working switch. Say so instead of silently reporting a smaller build.
      throw new AssetsError(
        `build-config: variant "${variant}" disables "${unit}", which assets-manifest.json does not contain`,
      );
    }
  }

  const units = [];
  const disabledUnits = [];
  /** @type {{path: string, bytes: number, sha256: string}[]} */
  const assetFiles = [];

  for (const unit of manifest.units) {
    if (disabled.has(unit.unit)) {
      const fromSources = sources.units.find((candidate) => candidate.unit === unit.unit);
      disabledUnits.push({ unit: unit.unit, files: [...fromSources.files].sort() });
      continue;
    }
    let bytes = 0;
    for (const file of unit.files) {
      assertSafePath(file.path, `${unit.unit}/${file.path}`);
      assetFiles.push({ path: file.path, bytes: file.bytes, sha256: file.sha256 });
      bytes += file.bytes;
    }
    units.push({ unit: unit.unit, files: unit.files.length, bytes });
  }

  if (units.length === 0) {
    throw new AssetsError(`build-config: variant "${variant}" disables every unit; an empty build is not a variant`);
  }

  const manifestBytes = fs.readFileSync(path.join(assetsDir, "assets-manifest.json"));
  const manifestIdentity = { bytes: manifestBytes.length, sha256: sha256Hex(manifestBytes) };

  const platforms = {};
  for (const name of platformNames(config)) {
    const platform = config.platforms[name];
    for (const generated of platform.generatedFiles ?? []) {
      if (generated.includes("/")) {
        throw new AssetsError(`build-config: ${name}.generatedFiles must be top-level names, "${generated}" is a path`);
      }
    }
    const files = [
      { path: platform.manifestWithinContainer, bytes: manifestIdentity.bytes, sha256: manifestIdentity.sha256 },
      ...assetFiles.map((file) => ({ ...file })),
    ].sort((a, b) => (a.path < b.path ? -1 : a.path > b.path ? 1 : 0));
    const bytes = files.reduce((sum, file) => sum + file.bytes, 0);
    platforms[name] = {
      container: platform.container,
      manifestWithinContainer: platform.manifestWithinContainer,
      files,
      generatedFiles: [...(platform.generatedFiles ?? [])].sort(),
      bytes,
    };
  }

  const document = {
    schemaVersion: EXPECTED_SCHEMA_VERSION,
    variant,
    assetsManifestDigest: manifest.assetsManifestDigest,
    units,
    disabledUnits,
    platforms,
  };
  return {
    document,
    totals: {
      units: units.length,
      assetBytes: units.reduce((sum, unit) => sum + unit.bytes, 0),
      disabled: disabledUnits.length,
    },
  };
}

/**
 * Compares a stored expected-assets.json with a freshly derived one.
 * @param {{ stored: any, expected: any }} input
 * @returns {string[]}
 */
export function checkExpectedAssets({ stored, expected }) {
  const problems = [];
  // Canonical bytes, not JSON.stringify: the two objects are built by different
  // code paths and key order is not part of the contract.
  if (canonicalize(stored) === canonicalize(expected)) return problems;

  if (stored.assetsManifestDigest !== expected.assetsManifestDigest) {
    problems.push(
      `assetsManifestDigest changed (${String(stored.assetsManifestDigest).slice(0, 12)}… -> ${String(
        expected.assetsManifestDigest,
      ).slice(0, 12)}…)`,
    );
  }
  const storedUnits = new Set((stored.units ?? []).map((unit) => unit.unit));
  const expectedUnits = new Set((expected.units ?? []).map((unit) => unit.unit));
  for (const unit of expectedUnits) if (!storedUnits.has(unit)) problems.push(`unit "${unit}" is missing`);
  for (const unit of storedUnits) if (!expectedUnits.has(unit)) problems.push(`unit "${unit}" is stale`);

  for (const name of Object.keys(expected.platforms ?? {})) {
    const storedFiles = new Map((stored.platforms?.[name]?.files ?? []).map((file) => [file.path, file]));
    const expectedFiles = new Map((expected.platforms?.[name]?.files ?? []).map((file) => [file.path, file]));
    for (const [filePath, file] of expectedFiles) {
      const storedFile = storedFiles.get(filePath);
      if (storedFile === undefined) problems.push(`${name}: "${filePath}" is missing`);
      else if (storedFile.bytes !== file.bytes) problems.push(`${name}: "${filePath}" changed size`);
      else if (storedFile.sha256 !== file.sha256) problems.push(`${name}: "${filePath}" changed hash`);
    }
    for (const filePath of storedFiles.keys()) {
      if (!expectedFiles.has(filePath)) problems.push(`${name}: "${filePath}" is stale`);
    }
  }
  if (problems.length === 0) problems.push("documents differ but no field-level difference was found");
  return problems;
}

/**
 * Walks `containerDir` and compares it with one platform's expectation.
 *
 * Three outcomes, and the distinction is the point:
 *   - expected file present with the right size and hash: checked;
 *   - a declared generated file (Info.plist): reported, not failed;
 *   - anything else: a problem, including files belonging to a disabled unit,
 *     because "it was disabled but still shipped" is exactly the packaging bug
 *     this check exists for.
 *
 * `allowExtra` is for a container the app shares with other code (RN puts
 * `index.android.bundle` and every library's model in the same `assets/`). The
 * app names what is its own; anything else still fails, because a stray file
 * under `dict/` is ours and "the app also writes there" is not a defence.
 *
 * @param {{
 *   expected: any,
 *   platform: string,
 *   containerDir: string,
 *   disabledFiles?: Map<string, string>,
 *   allowExtra?: Iterable<string>,
 *   fs: typeof import("node:fs"),
 *   path: typeof import("node:path"),
 *   crypto: typeof import("node:crypto"),
 * }} input
 * @returns {{ problems: string[], checked: string[], ignored: string[] }}
 */
export function verifyPackaged({ expected, platform, containerDir, disabledFiles, allowExtra, fs, path, crypto }) {
  const spec = expected.platforms?.[platform];
  if (spec === undefined) throw new AssetsError(`expected-assets: platform "${platform}" is not declared`);
  if (!fs.existsSync(containerDir) || !fs.statSync(containerDir).isDirectory()) {
    throw new AssetsError(`${containerDir} is not a directory`);
  }
  if (fs.lstatSync(containerDir).isSymbolicLink()) {
    throw new AssetsError(`${containerDir} is a symbolic link; pass the directory it points at`);
  }

  const problems = [];
  const checked = [];
  const ignored = [];
  /** @type {Map<string, string>} relative path -> absolute path */
  const found = new Map();
  /** Paths occupied by a symbolic link: already reported, so not "missing" too. */
  const linked = new Set();

  const walk = (directory, prefix) => {
    for (const entry of fs.readdirSync(directory, { withFileTypes: true })) {
      const relative = prefix === "" ? entry.name : `${prefix}/${entry.name}`;
      const absolute = path.join(directory, entry.name);
      if (entry.isDirectory()) {
        walk(absolute, relative);
      } else if (entry.isSymbolicLink()) {
        // A link holds no bytes of its own: readFileSync would follow it and hash
        // whatever sits at the other end, possibly outside the container. What
        // this verifier claims is that the file is packaged *here*.
        linked.add(relative);
        problems.push(`${relative}: is a symbolic link, not a packaged file`);
      } else if (entry.isFile()) {
        found.set(relative, absolute);
      } else {
        problems.push(`${relative}: not a regular file (devices do not ship sockets or fifos)`);
      }
    }
  };

  walk(containerDir, "");

  const generated = new Set(spec.generatedFiles ?? []);
  const expectedFiles = new Map(spec.files.map((file) => [file.path, file]));
  // A trailing slash means "everything under here"; a bare name means that one
  // file, so `dexopt` cannot silently swallow `dexoptimiser.so`.
  const extra = [...(allowExtra ?? [])].map((entry) => (entry.endsWith("/") ? entry : entry));

  for (const [relative, absolute] of found) {
    if (generated.has(relative)) {
      ignored.push(relative);
      continue;
    }
    if (expectedFiles.has(relative)) {
      // fall through to the size/digest comparison below
    } else if (extra.some((entry) => relative === entry || (entry.endsWith("/") && relative.startsWith(entry)))) {
      ignored.push(relative);
      continue;
    }
    const file = expectedFiles.get(relative);
    if (file === undefined) {
      const owner = disabledFiles?.get(relative);
      problems.push(
        owner === undefined
          ? `${relative}: unexpected file (${fs.statSync(absolute).size} bytes); packaging it was never declared`
          : `${relative}: belongs to disabled unit "${owner}" but is packaged anyway`,
      );
      continue;
    }
    const bytes = fs.readFileSync(absolute);
    if (bytes.length !== file.bytes) {
      problems.push(`${relative}: ${bytes.length} bytes, expected ${file.bytes}`);
      continue;
    }
    const digest = crypto.createHash("sha256").update(bytes).digest("hex");
    if (digest !== file.sha256) {
      problems.push(`${relative}: sha256 ${digest.slice(0, 12)}… does not match ${file.sha256.slice(0, 12)}…`);
      continue;
    }
    checked.push(relative);
  }

  for (const relative of expectedFiles.keys()) {
    // A link on an expected path is reported once, as a link. Saying "missing"
    // as well would describe the same defect twice and imply two fixes.
    if (!found.has(relative) && !linked.has(relative)) problems.push(`${relative}: missing from the artifact`);
  }

  checked.sort();
  ignored.sort();
  return { problems, checked, ignored };
}