#!/usr/bin/env python3
"""Generate the embedded fixed-version tzdb subset header for the tabular package.

The host build must not read the system tzdata, and both ends must share the same
rule set (design §5.6). The selected TZif blobs under cpp/base/tzdb are copied
verbatim into a generated header so the bytes compile into the native library on
every platform.

Usage:
    python3 scripts/gen_tzdb_header.py
"""

import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TZDB_DIR = ROOT / "packages" / "tabular" / "cpp" / "base" / "tzdb"
OUT = ROOT / "packages" / "tabular" / "cpp" / "base" / "tzdb_zones.hpp"
TZDB_VERSION = "2026f"


def identifier(iana: str) -> str:
    parts = [p for chunk in iana.split("/") for p in chunk.split("_")]
    return "kZone" + "".join(p.title() for p in parts)


def array_literal(data: bytes) -> str:
    lines = []
    for i in range(0, len(data), 16):
        chunk = ", ".join(f"0x{b:02x}" for b in data[i:i + 16])
        lines.append("    " + chunk)
    return ",\n".join(lines)


def main() -> None:
    zones = []
    for path in sorted(TZDB_DIR.rglob("*")):
        if not path.is_file():
            continue
        iana = path.relative_to(TZDB_DIR).as_posix()
        data = path.read_bytes()
        if data[:4] != b"TZif":
            raise SystemExit(f"not a TZif blob: {path}")
        zones.append((iana, identifier(iana), data))

    parts = [
        "#pragma once",
        "",
        "#include <cstddef>",
        "#include <cstdint>",
        "",
        "namespace nitro::onnx::tabular::base {",
        "",
        f"// Fixed IANA tzdb snapshot bundled into the native library (§5.6).",
        f"inline constexpr const char* kTzdbVersion = \"{TZDB_VERSION}\";",
        "",
    ]

    for iana, ident, data in zones:
        parts.append(f"// {iana}")
        parts.append(f"inline constexpr uint8_t {ident}[] = {{")
        parts.append(array_literal(data))
        parts.append("};")
        parts.append("")

    parts.append("struct EmbeddedZone {")
    parts.append("  const char* iana;")
    parts.append("  const uint8_t* data;")
    parts.append("  size_t len;")
    parts.append("};")
    parts.append("")
    parts.append("inline constexpr EmbeddedZone kEmbeddedZones[] = {")
    for iana, ident, data in zones:
        parts.append(f'  {{"{iana}", {ident}, sizeof({ident})}},')
    parts.append("};")
    parts.append("")
    parts.append("}  // namespace nitro::onnx::tabular::base")
    parts.append("")

    OUT.write_text("\n".join(parts))
    print(f"wrote {OUT.relative_to(ROOT)} ({len(zones)} zones)")


if __name__ == "__main__":
    main()
