#!/usr/bin/env python3
"""Cross-check the tabular tzdb reverse-lookup calibration against system zoneinfo.

The host C++ tests (``packages/tabular/cpp/tests/parser_contract_test.cpp``) pin
candidate epoch instants for the embedded ``America/New_York`` and
``Europe/London`` zones across 2024..2100. This script recomputes the same naive
local wall-clock times against ``zoneinfo`` so a footer-rule or transition change
can be re-calibrated from source instead of hand-editing timestamps in the test.

Resolution mirrors the engine contract:

* ``Unique``       — one candidate epoch.
* ``Ambiguous``    — two candidate epochs (fall-back repeats the wall clock).
* ``Nonexistent``  — no candidate epoch (spring-forward skips the wall clock).

Usage:
    python3 scripts/gen_tz_calibration.py
    python3 scripts/gen_tz_calibration.py --cpp   # emit C++ expectResolution rows

The embedded snapshot is ``2026f``; run this on a host whose zoneinfo matches
that snapshot before trusting the reference epochs.

Scope / limitation: the candidate search below is a brute-force epoch scan on a
30s grid around the naive local time. This is sufficient only for the current
New York / London probe set, whose offsets land on whole-minute boundaries. It
is NOT a generic TZif candidate generator: for zones with historical
second-level offsets, a 30s grid can miss a candidate. If the embedded subset
is ever widened, build candidates from ``fold=0``/``fold=1`` (the two pre/post
fold wall-clock interpretations) and verify each by a round-trip back to the
naive local time instead of relying on this scan.
"""

import argparse
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

# (year, month, day, hour, minute, second) -- mirrors the probes in
# parser_contract_test.cpp (tzdbRealRuleChecks).
PROBES = {
    "America/New_York": [
        # 2024 spring 2024-03-10 02:00 -> 03:00; fall 2024-11-03 02:00 -> 01:00.
        (2024, 3, 10, 1, 30, 0), (2024, 3, 10, 2, 30, 0),
        (2024, 3, 10, 3, 30, 0), (2024, 11, 3, 0, 30, 0),
        (2024, 11, 3, 1, 30, 0), (2024, 11, 3, 2, 30, 0),
        # 2025 / 2026 follow the footer's recurring annual rule.
        (2025, 3, 9, 1, 30, 0), (2025, 3, 9, 2, 30, 0), (2025, 3, 9, 3, 30, 0),
        (2025, 11, 2, 0, 30, 0), (2025, 11, 2, 1, 30, 0), (2025, 11, 2, 2, 30, 0),
        (2026, 3, 8, 1, 30, 0), (2026, 3, 8, 2, 30, 0), (2026, 3, 8, 3, 30, 0),
        (2026, 11, 1, 1, 30, 0), (2026, 11, 1, 2, 30, 0),
        # 2038, past the last explicit transition: footer-materialized intervals.
        (2038, 1, 1, 12, 0, 0), (2038, 3, 14, 1, 30, 0),
        (2038, 3, 14, 2, 30, 0), (2038, 3, 14, 3, 30, 0),
        (2038, 11, 7, 0, 30, 0), (2038, 11, 7, 1, 30, 0), (2038, 11, 7, 2, 30, 0),
        # 2100: a Gregorian century year that is NOT a leap year.
        (2100, 3, 14, 2, 30, 0), (2100, 11, 7, 0, 30, 0),
        (2100, 11, 7, 1, 30, 0),
    ],
    "Europe/London": [
        # 2024 spring 2024-03-31 01:00 -> 02:00; fall 2024-10-27 02:00 -> 01:00.
        (2024, 3, 31, 0, 30, 0), (2024, 3, 31, 1, 30, 0), (2024, 3, 31, 2, 30, 0),
        (2024, 10, 27, 0, 30, 0), (2024, 10, 27, 1, 30, 0), (2024, 10, 27, 2, 30, 0),
        (2025, 3, 30, 0, 30, 0), (2025, 3, 30, 1, 30, 0), (2025, 3, 30, 2, 30, 0),
        (2025, 10, 26, 0, 30, 0), (2025, 10, 26, 1, 30, 0), (2025, 10, 26, 2, 30, 0),
        (2026, 3, 29, 0, 30, 0), (2026, 3, 29, 1, 30, 0), (2026, 3, 29, 2, 30, 0),
        (2026, 10, 25, 0, 30, 0), (2026, 10, 25, 1, 30, 0), (2026, 10, 25, 2, 30, 0),
        (2038, 3, 28, 0, 30, 0), (2038, 3, 28, 1, 30, 0), (2038, 3, 28, 2, 30, 0),
        (2038, 10, 31, 0, 30, 0), (2038, 10, 31, 1, 30, 0), (2038, 10, 31, 2, 30, 0),
        (2100, 3, 28, 0, 30, 0), (2100, 3, 28, 1, 30, 0), (2100, 3, 28, 2, 30, 0),
        (2100, 10, 31, 0, 30, 0), (2100, 10, 31, 1, 30, 0),
    ],
}

# Brute-force window around the naive epoch covers both offsets (west/east up to
# ~14h). The 30s stepping relies on the offsets being whole-minute boundaries;
# valid for the current NY/London probes only (see module "Scope / limitation").
SCAN_SECONDS = 14 * 3600
SCAN_STEP = 30


def candidates(zi, naive_dt):
    """Return sorted candidate epochs whose zone-local wall clock equals naive_dt.

    30s-grid scan; not a generic fallback for second-level-offset zones.
    """
    naive = int(naive_dt.replace(tzinfo=timezone.utc).timestamp())
    found = set()
    for epoch in range(naive - SCAN_SECONDS, naive + SCAN_SECONDS + 1, SCAN_STEP):
        if datetime.fromtimestamp(epoch, zi).replace(tzinfo=None) == naive_dt:
            found.add(epoch)
    return sorted(found)


def classify(epochs):
    if not epochs:
        return "Nonexistent", 0
    if len(epochs) == 1:
        return "Unique", 1
    return "Ambiguous", 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpp", action="store_true",
                        help="emit C++ expectResolution rows instead of a table")
    args = parser.parse_args()

    for iana, probes in PROBES.items():
        zi = ZoneInfo(iana)
        short = "ny" if iana == "America/New_York" else "london"
        for (y, mo, d, h, mi, s) in probes:
            local = datetime(y, mo, d, h, mi, s)
            epochs = candidates(zi, local)
            resolution, count = classify(epochs)
            stamp = local.strftime("%Y-%m-%d %H:%M")
            if args.cpp:
                c0 = epochs[0] if count >= 1 else 0
                c1 = epochs[1] if count >= 2 else 0
                print(
                    f"  expectResolution(*{short}, {y}, {mo}, {d}, {h}, {mi}, {s}, "
                    f"engine::LocalTimeResolution::{resolution}, {count}, {c0}, {c1}, "
                    f"\"{short} {stamp} {resolution.lower()}\");"
                )
            else:
                cand = ", ".join(str(e) for e in epochs) or "-"
                print(f"{iana:20s} {stamp}  {resolution:11s} count={count}  epochs=[{cand}]")


if __name__ == "__main__":
    main()
