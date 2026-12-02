// The facade is a single re-export, so "building" it means emitting both the
// runtime module and its declaration from the same source. The emit is verbatim:
// whatever ships in lib/index.js has to be runnable JavaScript, and the source is
// therefore required to be a bare re-export statement. Anything else (interfaces,
// import type, generics) belongs in the domain package, not in the facade.
import fs from "node:fs";
import path from "node:path";

const here = path.dirname(new URL(import.meta.url).pathname);
const pkgDir = path.join(here, "..");
const libDir = path.join(pkgDir, "lib");

const code = fs
  .readFileSync(path.join(pkgDir, "src/index.ts"), "utf8")
  .split("\n")
  .filter(line => !line.trim().startsWith("//"))
  .join("\n")
  .trim();

const REEXPORT = /^export\s+(\*\s+from|\{[^}]*\}\s+from)\s+"[^"]+";?$/;
if (!REEXPORT.test(code)) {
  throw new Error(
    "[facade] src/index.ts must be a single re-export statement so it can be emitted " +
    "as both .js and .d.ts unchanged. Got:\n" + code
  );
}

fs.rmSync(libDir, { recursive: true, force: true });
fs.mkdirSync(libDir, { recursive: true });
fs.writeFileSync(path.join(libDir, "index.js"), code + "\n");
fs.writeFileSync(path.join(libDir, "index.d.ts"), code + "\n");
console.log("[facade] wrote lib/index.js and lib/index.d.ts");
