#!/usr/bin/env python3
"""Generate the §16.4.13 rollback fixture `ts_roll` (schema + manifest).

`ts_roll` exists to make a streaming forecasting chunk fail *after* the raw tail
has been appended, so a retried chunk proves the durable state did not move. It
shares `ts_lag`'s model (the `[N, L=3, F=2]` linear head, same engine windowing
and stride) and changes two things on the schema side:

    sequenceColumn: "sid"                    -> one cursor per series, so a
                                                second-series failure also proves
                                                the first one was not committed
    feature f0: transform [{kind: "log1p"}]  -> a value <= -1 rejects during
                                                feature derivation, i.e. after the
                                                tail append, not at input
                                                validation

No numeric reference is involved: the probe compares a failed-then-retried chunk
against the same chunks fed straight through on a fresh session, so the fixture
only has to place the reject correctly.

Everything needed is committed here: `ts_roll/model.onnx` plus this script, which
writes `ts_roll/schema.json` and `ts_roll/manifest.json` (digests recomputed from
the bytes on disk). To deploy, copy the three files into the harness fixture
assets:

    TestOnnx/android/app/src/main/assets/fixtures/ts_roll/
    TestOnnx/ios/... (wherever the harness bundle source sits)

The probe itself (assertions, expected log, negative control) is documented in
`dev/tabular-rollback-probe.md`.

Usage:
    python3 dev/tabular-fixtures/export_rollback_fixture.py
"""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "ts_roll"

# Fallback model source for a checkout that still has the local spike artifacts.
FALLBACK_MODEL = ROOT.parent / "tabular-spike" / "models" / "ts_lag.onnx"

# Mirrors ts_lag's schema with the two rollback-specific edits above. Kept inline
# so regenerating does not depend on the local-only dev/tabular-spike tree.
SCHEMA = {
    "task": "forecasting",
    "timeColumn": "t",
    "windowLength": 3,
    "horizon": 2,
    "stride": 2,
    "target": "y",
    "features": {
        "continuous": [
            {
                "name": "f0",
                "op": "raw",
                "source": ["f0"],
                "transform": [{"kind": "log1p"}],
            },
            {
                "name": "f1lag",
                "op": "lag",
                "source": ["f1"],
                "lagSteps": 1,
                "missing": {"kind": "fixed", "value": 0.0},
            },
        ],
        "categorical": [],
    },
    "inputs": [
        {
            "name": "input",
            "dtype": "float32",
            "shape": ["N", 3, 2],
            "columns": ["f0", "f1lag"],
        }
    ],
    "output": {
        "task": "forecasting",
        "name": "variable",
        "dtype": "float32",
        "kind": "regression",
        "activation": "identity",
    },
    "sequenceColumn": "sid",
}

MANIFEST = {
    "revision": "0.1.0",
    "opset": 18,
    "exportFramework": "onnx hand-built (linear head)",
    "exportedAt": "2026-12-31T00:00:00.000000+00:00",
    "precision": "float32",
    "usesFutureRows": False,
    "modelFile": "model.onnx",
    "assets": {},
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    model_path = OUT / "model.onnx"
    if not model_path.exists():
        if not FALLBACK_MODEL.exists():
            raise SystemExit(
                "missing ts_roll/model.onnx and no local fallback; restore the committed model first"
            )
        model_path.write_bytes(FALLBACK_MODEL.read_bytes())

    schema_path = OUT / "schema.json"
    schema_path.write_text(json.dumps(SCHEMA, indent=2))

    manifest = dict(MANIFEST)
    manifest["schemaSha256"] = hashlib.sha256(schema_path.read_bytes()).hexdigest()
    manifest["modelSha256"] = hashlib.sha256(model_path.read_bytes()).hexdigest()
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))

    print(f"wrote {OUT}")
    for name in ("model.onnx", "schema.json", "manifest.json"):
        size = (OUT / name).stat().st_size
        digest = hashlib.sha256((OUT / name).read_bytes()).hexdigest()[:12]
        print(f"  {name:14s} {size:6d} B  {digest}")


if __name__ == "__main__":
    main()
