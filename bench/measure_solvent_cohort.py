#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""How much solvent an entry carries, against its resolution.

A model at moderate resolution carrying no water is almost certainly
incomplete, and unmodelled solvent inflates R, R-free and the per-residue
real-space fit across the whole structure. The amount of modelled solvent
is therefore read against what entries at the same resolution carry:
waters per 100 non-water residues, summarised by resolution band.

The relationship between resolution and modelled solvent is measured and
no rule of thumb is used. It is taken over the cached validation reports,
each of which lists every modelled residue including waters, and each of
which states its own resolution.

Scope. A resolution-matched distribution says what entries at that
resolution usually carry. It does not establish that a model with few
waters is wrong: an entry may legitimately sit anywhere in it, as a
tightly-packed structure, a membrane protein or a low-solvent-content
crystal does. The low end of the distribution is a question to ask, not a
defect to assert. The entries are released ones, a different population
from a submission in preparation.

    ./.venv/bin/python -I bench/measure_solvent_cohort.py

Reads bench/reports/*.xml.gz and writes bench/solvent_cohort.json, which
stores this text under `what_this_establishes`.
"""
from __future__ import annotations

import gzip
import json
import pathlib
import statistics
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from depverdict.diagnose.valreport import ValidationReport      # noqa: E402

CACHE = ROOT / "bench" / "reports"
OUT = ROOT / "bench" / "solvent_cohort.json"
#: Resolution bands in Angstrom, fixed before the counting, so that the
#: boundaries do not depend on the result.
BANDS = ((0.0, 1.5), (1.5, 1.8), (1.8, 2.1), (2.1, 2.5),
         (2.5, 3.0), (3.0, 99.0))


def main() -> int:
    files = sorted(CACHE.glob("*.xml.gz"))
    if not files:
        OUT.write_text(json.dumps({
            "measured": False,
            "why": f"no cached report in {CACHE}, so the relationship was "
                   f"not measured. NOT a finding that there is none."},
            indent=2))
        print(f"wrote {OUT}: NOT MEASURED, empty cache")
        return 2

    tmp = ROOT / "bench" / "_tmp_solvent.xml"
    rows, skipped = [], []
    for f in files:
        code = f.name.split(".")[0]
        try:
            tmp.write_bytes(gzip.decompress(f.read_bytes()))
            vr = ValidationReport(str(tmp))
            res = vr.summary().get("resolution")
            rs = vr.residues()
        except Exception as e:                              # noqa: BLE001
            skipped.append({"entry": code,
                            "why": f"{type(e).__name__}: {e}"[:120]})
            continue
        if res is None:
            skipped.append({"entry": code,
                            "why": "the report states no resolution"})
            continue
        waters = sum(1 for r in rs if r["resname"] == "HOH")
        poly = sum(1 for r in rs if r["resname"] != "HOH")
        if not poly:
            skipped.append({"entry": code,
                            "why": "no non-water residue, so a ratio has "
                                   "no denominator"})
            continue
        rows.append({"entry": code, "resolution": res, "waters": waters,
                     "residues": poly,
                     "waters_per_100_residues": round(
                         100.0 * waters / poly, 2)})
    tmp.unlink(missing_ok=True)

    bands = []
    for lo, hi in BANDS:
        inb = [r for r in rows if lo <= r["resolution"] < hi]
        if not inb:
            bands.append({"lo": lo, "hi": hi, "n": 0,
                          "why": "no entry in this band, so nothing is "
                                 "stated for it"})
            continue
        v = sorted(r["waters_per_100_residues"] for r in inb)
        q = statistics.quantiles(v, n=10) if len(v) >= 10 else None
        bands.append({
            "lo": lo, "hi": hi, "n": len(inb),
            "median": round(statistics.median(v), 2),
            "p10": round(q[0], 2) if q else None,
            "p25": round(statistics.quantiles(v, n=4)[0], 2)
                   if len(v) >= 4 else None,
            "p75": round(statistics.quantiles(v, n=4)[2], 2)
                   if len(v) >= 4 else None,
            "min": v[0], "max": v[-1],
            "n_with_zero_waters": sum(1 for x in v if x == 0),
        })

    out = {"measured": True, "entries": len(rows),
           "skipped": len(skipped), "skipped_detail": skipped[:10],
           "bands": bands, "rows": rows,
           "what_this_establishes": __doc__.strip()}
    OUT.write_text(json.dumps(out, indent=2))
    print(f"  {len(rows)} entry(ies) measured, {len(skipped)} skipped\n")
    print(f"  {'band (A)':14} {'n':>4} {'p10':>7} {'p25':>7} "
          f"{'median':>8} {'p75':>7} {'zero':>5}")
    for b in bands:
        if not b["n"]:
            print(f"  {b['lo']:.1f}-{b['hi']:.1f}        0   no entry")
            continue
        print(f"  {b['lo']:.1f}-{b['hi']:.1f}{'':8} {b['n']:>4} "
              f"{str(b['p10']):>7} {str(b['p25']):>7} "
              f"{b['median']:>8} {str(b['p75']):>7} "
              f"{b['n_with_zero_waters']:>5}")
    print(f"\n  wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
