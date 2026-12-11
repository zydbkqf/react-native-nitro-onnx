// RFC 8785 (JCS) canonical JSON plus the digest helpers every generator uses.
//
// Three things are rejected on purpose, because a canonical form that silently
// repairs its input produces digests that nobody can reproduce:
//
//   - duplicate object keys (JSON.parse keeps the last one and says nothing),
//   - unpaired surrogates (JSON.stringify since ES2019 emits U+FFFD escapes for
//     them, which would make two different inputs hash the same),
//   - non-finite numbers (NaN / Infinity have no JSON representation).
//
// Numbers and strings follow ECMAScript: `String(n)` is exactly the shortest
// round-trip form JCS §3.2.2.3 asks for, and `JSON.stringify(s)` escapes only
// what JCS §3.2.2.2 allows once the string is known to be well-formed.

import { createHash } from "node:crypto";

/** Maximum nesting depth accepted by the parser. Deeper input is a bug, not data. */
const MAX_DEPTH = 64;

export class JsonError extends Error {
  constructor(message, path) {
    super(path ? `${path}: ${message}` : message);
    this.name = "JsonError";
    this.path = path;
  }
}

/**
 * Parses JSON with the checks JSON.parse skips.
 * @param {string} text
 * @returns {unknown}
 */
export function parseJsonStrict(text) {
  const source = String(text);
  let at = 0;

  const fail = (message) => {
    throw new JsonError(`${message} at offset ${at}`);
  };

  const skipSpace = () => {
    while (at < source.length) {
      const c = source[at];
      if (c === " " || c === "\t" || c === "\n" || c === "\r") at += 1;
      else break;
    }
  };

  const parseString = () => {
    at += 1; // opening quote
    let out = "";
    for (;;) {
      if (at >= source.length) fail("unterminated string");
      const c = source[at];
      if (c === '"') {
        at += 1;
        break;
      }
      if (c === "\\") {
        const escape = source[at + 1];
        at += 2;
        switch (escape) {
          case '"': out += '"'; break;
          case "\\": out += "\\"; break;
          case "/": out += "/"; break;
          case "b": out += "\b"; break;
          case "f": out += "\f"; break;
          case "n": out += "\n"; break;
          case "r": out += "\r"; break;
          case "t": out += "\t"; break;
          case "u": {
            const hex = source.slice(at, at + 4);
            if (!/^[0-9a-fA-F]{4}$/.test(hex)) fail("bad \\u escape");
            out += String.fromCharCode(parseInt(hex, 16));
            at += 4;
            break;
          }
          default:
            fail(`unknown escape \\${escape ?? ""}`);
        }
        continue;
      }
      const code = c.charCodeAt(0);
      if (code < 0x20) fail("raw control character in string");
      out += c;
      at += 1;
    }
    assertWellFormed(out);
    return out;
  };

  const parseNumber = () => {
    const rest = source.slice(at);
    const match = /^-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?/.exec(rest);
    if (!match) fail("bad number");
    at += match[0].length;
    const value = Number(match[0]);
    if (!Number.isFinite(value)) fail("number is not finite");
    return value;
  };

  const parseValue = (depth) => {
    if (depth > MAX_DEPTH) fail("nesting too deep");
    skipSpace();
    if (at >= source.length) fail("unexpected end of input");
    const c = source[at];
    if (c === "{") {
      at += 1;
      const object = {};
      const seen = new Set();
      skipSpace();
      if (source[at] === "}") {
        at += 1;
        return object;
      }
      for (;;) {
        skipSpace();
        if (source[at] !== '"') fail("expected a string key");
        const key = parseString();
        if (seen.has(key)) throw new JsonError(`duplicate key ${JSON.stringify(key)}`);
        seen.add(key);
        skipSpace();
        if (source[at] !== ":") fail("expected ':'");
        at += 1;
        // defineProperty keeps "__proto__" an ordinary own property.
        Object.defineProperty(object, key, {
          value: parseValue(depth + 1),
          enumerable: true,
          writable: true,
          configurable: true,
        });
        skipSpace();
        if (source[at] === ",") {
          at += 1;
          continue;
        }
        if (source[at] === "}") {
          at += 1;
          return object;
        }
        fail("expected ',' or '}'");
      }
    }
    if (c === "[") {
      at += 1;
      const array = [];
      skipSpace();
      if (source[at] === "]") {
        at += 1;
        return array;
      }
      for (;;) {
        array.push(parseValue(depth + 1));
        skipSpace();
        if (source[at] === ",") {
          at += 1;
          continue;
        }
        if (source[at] === "]") {
          at += 1;
          return array;
        }
        fail("expected ',' or ']'");
      }
    }
    if (c === '"') return parseString();
    if (source.startsWith("true", at)) {
      at += 4;
      return true;
    }
    if (source.startsWith("false", at)) {
      at += 5;
      return false;
    }
    if (source.startsWith("null", at)) {
      at += 4;
      return null;
    }
    return parseNumber();
  };

  const value = parseValue(0);
  skipSpace();
  if (at !== source.length) fail("trailing content after the top-level value");
  return value;
}

/**
 * Throws unless `text` is well-formed UTF-16 (no unpaired surrogates).
 * @param {string} text
 */
export function assertWellFormed(text) {
  for (let i = 0; i < text.length; i += 1) {
    const unit = text.charCodeAt(i);
    if (unit >= 0xd800 && unit <= 0xdbff) {
      const next = text.charCodeAt(i + 1);
      if (!(next >= 0xdc00 && next <= 0xdfff)) {
        throw new JsonError(`unpaired high surrogate at index ${i}`);
      }
      i += 1;
    } else if (unit >= 0xdc00 && unit <= 0xdfff) {
      throw new JsonError(`unpaired low surrogate at index ${i}`);
    }
  }
}

/** RFC 8785 §3.2.2.3: ECMAScript number serialization, with -0 folded to 0. */
function canonicalNumber(value) {
  if (!Number.isFinite(value)) throw new JsonError(`non-finite number ${value}`);
  if (value === 0) return "0";
  return String(value);
}

/**
 * Serializes a value in JCS form. Object keys sort by UTF-16 code unit, which is
 * what the `<` operator does on JavaScript strings; arrays keep their order
 * because it carries meaning (`id2label` is a mapping, not a set).
 * @param {unknown} value
 * @returns {string}
 */
export function canonicalize(value) {
  if (value === null || value === undefined) return "null";
  switch (typeof value) {
    case "boolean":
      return value ? "true" : "false";
    case "number":
      return canonicalNumber(value);
    case "string":
      assertWellFormed(value);
      return JSON.stringify(value);
    case "object": {
      if (Array.isArray(value)) {
        return `[${value.map((item) => canonicalize(item)).join(",")}]`;
      }
      const keys = Object.keys(value).sort();
      const parts = [];
      for (const key of keys) {
        const item = value[key];
        if (item === undefined) continue;
        assertWellFormed(key);
        parts.push(`${JSON.stringify(key)}:${canonicalize(item)}`);
      }
      return `{${parts.join(",")}}`;
    }
    default:
      throw new JsonError(`cannot canonicalize a ${typeof value}`);
  }
}

/**
 * sha256 of raw UTF-8 text, lowercase hex. Used where the digest input is a
 * documented line format rather than JSON (`tokenizerDigest`, artifact digests).
 * @param {string} text
 * @returns {string}
 */
export function sha256OfText(text) {
  return createHash("sha256").update(text, "utf8").digest("hex");
}

/**
 * sha256 of the canonical UTF-8 bytes, lowercase hex.
 * @param {unknown} value
 * @returns {string}
 */
export function digestOf(value) {
  return createHash("sha256").update(canonicalize(value), "utf8").digest("hex");
}

/**
 * Drops keys whose value is undefined so `JSON.stringify` output stays canonical.
 * Used when composing digest inputs from optional fields.
 * @param {Record<string, unknown>} object
 * @returns {Record<string, unknown>}
 */
export function compactObject(object) {
  const out = {};
  for (const [key, value] of Object.entries(object)) {
    if (value !== undefined) out[key] = value;
  }
  return out;
}

/**
 * Reads a JSON file, keeps the raw text so `--check` can compare bytes.
 * @param {import("node:fs").PathLike} file
 * @param {typeof import("node:fs")} fs
 * @returns {{ value: unknown, text: string }}
 */
export function readJsonFile(fs, file) {
  const text = fs.readFileSync(file, "utf8");
  try {
    return { value: parseJsonStrict(text), text };
  } catch (error) {
    if (error instanceof JsonError) {
      throw new JsonError(`${file}: ${error.message}`);
    }
    throw error;
  }
}

/** Serializes for a committed file: canonical form plus a trailing newline. */
export function formatJsonFile(value) {
  return `${prettyCanonical(value)}\n`;
}

/**
 * Human-reviewable canonical form: same key order as the digest, two-space
 * indent. Never hashed — the digest always comes from `canonicalize`.
 * @param {unknown} value
 * @param {number} [depth]
 */
export function prettyCanonical(value, depth = 0) {
  const pad = "  ".repeat(depth);
  const inner = "  ".repeat(depth + 1);
  if (value === null || value === undefined) return "null";
  if (Array.isArray(value)) {
    if (value.length === 0) return "[]";
    const items = value.map((item) => `${inner}${prettyCanonical(item, depth + 1)}`);
    return `[\n${items.join(",\n")}\n${pad}]`;
  }
  if (typeof value === "object") {
    const keys = Object.keys(value).sort();
    if (keys.length === 0) return "{}";
    const items = keys
      .filter((key) => value[key] !== undefined)
      .map((key) => `${inner}${JSON.stringify(key)}: ${prettyCanonical(value[key], depth + 1)}`);
    return `{\n${items.join(",\n")}\n${pad}}`;
  }
  return canonicalize(value);
}