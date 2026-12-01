#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Compare two series records on the entries they have in common.

Two runs over different cohorts do not measure a code change: totals over a
larger input set differ because of the inputs as well as the code. The
comparison is therefore restricted to the entries both records carry, and
the entries only one carries are named rather than included. The totals over
each record's own full set are printed separately and are not comparable
with one another.

Run: python3 -I bench/compare_series_runs.py NEW.json OLD.json
Exit 0 compared, 2 an input was missing or the two share no entry.
"""
from __future__ import annotations

import json
import pathlib
import sys

FIELDS = ("flags_considered", "n_proposed", "n_applied", "n_declined",
          "n_cleared", "n_judged", "n_targeted")


def rows_of(d: dict) -> dict:
    return {r["entry"]: r for r in d.get("rows", []) if r.get("entry")}


def main(argv=None) -> int:
    a = argv or sys.argv[1:]
    if len(a) < 2:
        print("give the new record and the old one. NOT A PASS.")
        return 2
    new_p, old_p = pathlib.Path(a[0]), pathlib.Path(a[1])
    for p in (new_p, old_p):
        if not p.exists():
            print(f"{p} is absent, so nothing was compared. NOT A PASS.")
            return 2
    new, old = json.loads(new_p.read_text()), json.loads(old_p.read_text())
    nr, orr = rows_of(new), rows_of(old)
    common = sorted(set(nr) & set(orr))
    only_new = sorted(set(nr) - set(orr))
    only_old = sorted(set(orr) - set(nr))
    print(f"  new {new_p.name}: {len(nr)} entries, digest "
          f"{new.get('process_digest')}")
    print(f"  old {old_p.name}: {len(orr)} entries, digest "
          f"{old.get('process_digest')}")
    print(f"  in common: {len(common)}")
    print(f"  only in the new record: {len(only_new)} {only_new}")
    print(f"  only in the old record: {len(only_old)} {only_old}")
    if not common:
        print("  the two records share no entry, so this establishes "
              "nothing. NOT A PASS.")
        return 2

    moved = []
    for e in common:
        diff = {f: (orr[e].get(f), nr[e].get(f)) for f in FIELDS
                if orr[e].get(f) != nr[e].get(f)}
        if orr[e].get("state") != nr[e].get("state"):
            diff["state"] = (orr[e].get("state"), nr[e].get("state"))
        if diff:
            moved.append((e, diff))
    print(f"\n  {len(moved)} of {len(common)} common entries changed")
    for e, diff in moved:
        print(f"    {e}: " + ", ".join(f"{k} {v[0]} -> {v[1]}"
                                       for k, v in sorted(diff.items())))

    def tot(rows, entries, field):
        return sum((rows[e].get(field) or 0) for e in entries)

    print(f"\n  totals over the {len(common)} common entries:")
    print(f"    {'field':24s} {'old':>8s} {'new':>8s}")
    for f in FIELDS:
        print(f"    {f:24s} {tot(orr, common, f):8d} "
              f"{tot(nr, common, f):8d}")
    print(f"\n  totals over EACH record's own full set, which are not "
          f"comparable with one another:")
    for label, d in (("old", old), ("new", new)):
        t = d.get("totals", {})
        print(f"    {label}: {t.get('flags_considered')} flags, "
              f"{t.get('proposed')} proposed, {t.get('applied')} applied, "
              f"{t.get('declined')} declined, {t.get('cleared')} of "
              f"{t.get('judged')} cleared, {t.get('new_outliers')} new")
    # The closing statement is chosen by what was measured.
    if moved:
        print(f"\n  => the code change moved {len(moved)} of {len(common)} "
              f"common entries, so the difference in the full totals is "
              f"NOT the cohort alone.")
    else:
        print(f"\n  => no common entry changed, so every difference in the "
              f"full totals is the cohort: the new record covers "
              f"{len(only_new)} entries the old one skipped.")
    print("  WHAT THIS DOES NOT ESTABLISH: that either record is right. It "
          "separates a change in the code from a change in the input set, "
          "which a comparison of totals over different cohorts cannot.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
