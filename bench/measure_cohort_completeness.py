#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""What completeness do real deposited structures report?

An empirical distribution is reported beside the published threshold. A
journal criterion says what triggers a request for explanation. It does
not say what a reviewer is used to seeing, and a depositor deciding
whether their own figure is unusual needs the second. The record carries
the criterion as the trigger for each quantity, and this script measures
the archive against it.

`_reflns.percent_possible_obs` is the depositor's own overall
completeness and `_reflns_shell.percent_possible_all` the per-shell
figure, the outermost shell being the one journals name. Both are what
the depositor stated, not a recomputation, which is the quantity wanted
here because the question is what a stated figure looks like in the
archive.

An entry that states neither is counted, and is listed in the record
with empty fields. A distribution over the entries that record a field
is a statement about recording practice as much as about completeness.

The script prints the result. It writes a record only when `-o` is given.

    python3 -I bench/measure_cohort_completeness.py [-d DIR] [-o OUT]
"""
from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]

import gemmi

#: The Acta Crystallographica Section F evaluation criteria name these
#: two figures as triggers for a required explanation. The count and the
#: fraction of entries below each are reported with the percentiles.
ACTA_F_OVERALL_TRIGGER = 93.0
ACTA_F_OUTER_SHELL_TRIGGER = 70.0


def _float(s):
    try:
        v = float(s)
    except (TypeError, ValueError):
        return None
    return v if 0.0 <= v <= 100.0 else None


def harvest(path: pathlib.Path) -> dict:
    """The depositor's stated completeness, overall and outermost shell."""
    doc = gemmi.cif.read(str(path))
    blk = doc.sole_block()
    out = {"entry": blk.name, "path": str(path),
           "overall": None, "outer_shell": None,
           "outer_shell_d_high": None, "resolution": None}
    out["overall"] = _float(blk.find_value("_reflns.percent_possible_obs"))
    out["resolution"] = _float(blk.find_value("_refine.ls_d_res_high")) \
        if blk.find_value("_refine.ls_d_res_high") else None
    try:
        out["resolution"] = float(
            blk.find_value("_refine.ls_d_res_high"))
    except (TypeError, ValueError):
        pass
    # The outermost shell is the one with the smallest d_res_high, not
    # the last row. Shell tables are written in either order, so the last
    # row is the lowest-resolution shell in some entries.
    rows = []
    for r in blk.find("_reflns_shell.", ["d_res_high",
                                         "percent_possible_all"]):
        d, pc = _float(r[0]) if r[0] not in (".", "?") else None, _float(r[1])
        try:
            d = float(r[0])
        except (TypeError, ValueError):
            d = None
        if d is not None and pc is not None:
            rows.append((d, pc))
    if rows:
        d, pc = min(rows, key=lambda x: x[0])
        out["outer_shell"], out["outer_shell_d_high"] = pc, d
    out["n_shell_rows"] = len(rows)
    return out


def summarise(vals, name, trigger):
    vals = sorted(v for v in vals if v is not None)
    if not vals:
        return {"quantity": name, "status": "NOT MEASURED", "n": 0,
                "reason": "no entry in this cohort stated the field"}
    q = statistics.quantiles(vals, n=100) if len(vals) >= 100 else None
    return {"quantity": name, "status": "MEASURED", "n": len(vals),
            "min": round(vals[0], 1), "max": round(vals[-1], 1),
            "median": round(statistics.median(vals), 1),
            "p1": round(q[0], 1) if q else None,
            "p5": round(q[4], 1) if q else None,
            "p10": round(q[9], 1) if q else None,
            "p25": round(q[24], 1) if q else None,
            "trigger": trigger,
            "n_below_trigger": sum(1 for v in vals if v < trigger),
            "fraction_below_trigger":
                round(sum(1 for v in vals if v < trigger) / len(vals), 4)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("-d", default="bench/cohort_files")
    ap.add_argument("-o", "--out", dest="out", default="")
    a = ap.parse_args()

    files = sorted(p for p in pathlib.Path(a.d).glob("*.cif")
                   if not p.name.endswith("-sf.cif"))
    rows, failed = [], []
    for p in files:
        try:
            rows.append(harvest(p))
        except Exception as exc:                          # noqa: BLE001
            failed.append({"path": str(p),
                           "error": f"{type(exc).__name__}: {exc}"})

    stated_overall = [r for r in rows if r["overall"] is not None]
    stated_outer = [r for r in rows if r["outer_shell"] is not None]

    rec = {"generator": str(pathlib.Path(__file__).resolve().relative_to(ROOT)), "directory": a.d,
           "coordinate_files": len(files),
           "parsed": len(rows), "could_not_parse": failed,
           "stated_overall_completeness": len(stated_overall),
           "stated_outer_shell_completeness": len(stated_outer),
           "stated_neither": sum(1 for r in rows
                                 if r["overall"] is None
                                 and r["outer_shell"] is None),
           "overall": summarise([r["overall"] for r in rows],
                                "overall completeness, per cent",
                                ACTA_F_OVERALL_TRIGGER),
           "outer_shell": summarise([r["outer_shell"] for r in rows],
                                    "outermost shell completeness, per cent",
                                    ACTA_F_OUTER_SHELL_TRIGGER),
           "entries": rows,
           "what_this_does_not_establish": (
               "that a figure is correct. These are the values the "
               "DEPOSITOR stated, not recomputations from the "
               "reflection data, and an entry that overstates its own "
               "completeness is counted at the figure it claimed. It is "
               "the right quantity for the question 'what does a stated "
               "figure look like in the archive' and the wrong one for "
               "'how complete are archive datasets'.")}

    print(f"{len(files)} coordinate files, {len(rows)} parsed, "
          f"{len(failed)} could not be read")
    print(f"  stated overall completeness: {len(stated_overall)}")
    print(f"  stated outermost-shell completeness: {len(stated_outer)}")
    print(f"  stated NEITHER: {rec['stated_neither']}")
    for key in ("overall", "outer_shell"):
        s = rec[key]
        print(f"\n{s['quantity']}")
        if s["status"] != "MEASURED":
            print(f"  NOT MEASURED: {s['reason']}")
            continue
        print(f"  n={s['n']}  min {s['min']}  p1 {s['p1']}  p5 {s['p5']}  "
              f"p10 {s['p10']}  p25 {s['p25']}  median {s['median']}  "
              f"max {s['max']}")
        print(f"  below the {s['trigger']} per cent trigger: "
              f"{s['n_below_trigger']} of {s['n']} "
              f"({100*s['fraction_below_trigger']:.1f} per cent)")
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(rec, indent=1) + "\n")
        print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
