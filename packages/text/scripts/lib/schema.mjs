// A small JSON Schema subset, enough for the two manifests this package owns.
//
// Deliberately not a general validator: it implements the keywords the schemas
// actually use and rejects any keyword it does not understand, so a typo in a
// schema fails loudly instead of silently validating nothing. Supported:
// $ref (local #/$defs/*), type, const, enum, required, properties,
// additionalProperties, items, minItems, uniqueItems, pattern, minLength,
// minimum, maximum, oneOf.
//
// Messages carry a JSON-pointer-ish path (`units[0].files[1].sha256`) because a
// bare "expected string" is useless when the input is a hundred lines long.

import { canonicalize } from "./jcs.mjs";

const SUPPORTED = new Set([
  "$schema",
  "$id",
  "$defs",
  "$comment",
  "$ref",
  "oneOf",
  "title",
  "description",
  "default",
  "type",
  "const",
  "enum",
  "required",
  "properties",
  "additionalProperties",
  "items",
  "minItems",
  "uniqueItems",
  "pattern",
  "minLength",
  "minimum",
  "maximum",
]);

export class SchemaError extends Error {
  constructor(message) {
    super(message);
    this.name = "SchemaError";
  }
}

/** Fails if the schema uses a keyword this validator does not implement. */
export function assertSupportedSchema(schema, path = "#") {
  if (schema === null || typeof schema !== "object") return;
  for (const [key, value] of Object.entries(schema)) {
    if (!SUPPORTED.has(key)) throw new SchemaError(`${path}: unsupported keyword "${key}"`);
    if (key === "properties" || key === "$defs") {
      for (const [name, child] of Object.entries(value)) {
        assertSupportedSchema(child, `${path}/${key}/${name}`);
      }
    } else if (key === "items" || key === "additionalProperties") {
      if (typeof value === "object") assertSupportedSchema(value, `${path}/${key}`);
    } else if (key === "oneOf") {
      value.forEach((child, index) => assertSupportedSchema(child, `${path}/${key}/${index}`));
    }
  }
}

function typeOf(value) {
  if (value === null) return "null";
  if (Array.isArray(value)) return "array";
  if (Number.isInteger(value)) return "integer";
  return typeof value;
}

function matchesType(value, expected) {
  const actual = typeOf(value);
  if (expected === "number") return actual === "number" || actual === "integer";
  return actual === expected;
}

function resolveRef(root, ref) {
  if (!ref.startsWith("#/")) throw new SchemaError(`unsupported $ref "${ref}"`);
  let node = root;
  for (const raw of ref.slice(2).split("/")) {
    const key = raw.replace(/~1/g, "/").replace(/~0/g, "~");
    node = node?.[key];
    if (node === undefined) throw new SchemaError(`unresolved $ref "${ref}"`);
  }
  return node;
}

/**
 * @param {unknown} schema
 * @param {unknown} value
 * @returns {string[]} human-readable violations; empty means valid
 */
export function validate(schema, value) {
  const errors = [];
  const root = schema;

  const walk = (node, current, path) => {
    if (node === true || node === undefined) return;
    if (node === false) {
      errors.push(`${path}: no value allowed here`);
      return;
    }
    if (node.$ref) {
      walk(resolveRef(root, node.$ref), current, path);
      return;
    }

    if (node.oneOf !== undefined) {
      // "Exactly one" matters: a value matching two branches means the branches
      // overlap and the schema no longer says what it looks like it says.
      const matches = node.oneOf.filter((branch) => validate(branch, current).length === 0);
      if (matches.length !== 1) {
        errors.push(`${path}: matches ${matches.length} of the oneOf branches, expected exactly 1`);
        return;
      }
    }

    if (node.type !== undefined) {
      const expected = Array.isArray(node.type) ? node.type : [node.type];
      if (!expected.some((item) => matchesType(current, item))) {
        errors.push(`${path}: expected ${expected.join(" or ")}, got ${typeOf(current)}`);
        return;
      }
    }

    if (node.const !== undefined && canonicalize(current) !== canonicalize(node.const)) {
      errors.push(`${path}: expected ${canonicalize(node.const)}, got ${canonicalize(current)}`);
    }

    if (node.enum !== undefined) {
      const allowed = node.enum.map((item) => canonicalize(item));
      if (!allowed.includes(canonicalize(current))) {
        errors.push(`${path}: expected one of ${allowed.join(", ")}, got ${canonicalize(current)}`);
      }
    }

    if (typeof current === "string") {
      if (node.minLength !== undefined && current.length < node.minLength) {
        errors.push(`${path}: shorter than ${node.minLength} characters`);
      }
      if (node.pattern !== undefined && !new RegExp(node.pattern, "u").test(current)) {
        errors.push(`${path}: does not match ${node.pattern}`);
      }
    }

    if (typeof current === "number") {
      if (node.minimum !== undefined && current < node.minimum) {
        errors.push(`${path}: below the minimum ${node.minimum}`);
      }
      if (node.maximum !== undefined && current > node.maximum) {
        errors.push(`${path}: above the maximum ${node.maximum}`);
      }
    }

    if (Array.isArray(current)) {
      if (node.minItems !== undefined && current.length < node.minItems) {
        errors.push(`${path}: needs at least ${node.minItems} item(s)`);
      }
      if (node.uniqueItems === true) {
        const seen = new Set();
        for (const item of current) {
          const key = canonicalize(item);
          if (seen.has(key)) errors.push(`${path}: duplicate item ${key}`);
          seen.add(key);
        }
      }
      if (node.items !== undefined) {
        current.forEach((item, index) => walk(node.items, item, `${path}[${index}]`));
      }
    }

    if (current !== null && typeof current === "object" && !Array.isArray(current)) {
      const properties = node.properties ?? {};
      for (const name of node.required ?? []) {
        if (!(name in current)) errors.push(`${path}: missing required field "${name}"`);
      }
      for (const [name, item] of Object.entries(current)) {
        const child = `${path}.${name}`;
        if (Object.hasOwn(properties, name)) {
          walk(properties[name], item, child);
          continue;
        }
        if (node.additionalProperties === false) {
          errors.push(`${child}: unknown field`);
        } else if (typeof node.additionalProperties === "object") {
          walk(node.additionalProperties, item, child);
        }
      }
    }
  };

  walk(schema, value, "$");
  return errors;
}

/**
 * Validates and throws one aggregated error, for callers that have nothing
 * useful to do with the individual messages.
 * @param {unknown} schema
 * @param {unknown} value
 * @param {string} what
 */
export function assertValid(schema, value, what) {
  const errors = validate(schema, value);
  if (errors.length > 0) {
    throw new SchemaError(`${what} does not match its schema:\n  ${errors.join("\n  ")}`);
  }
}