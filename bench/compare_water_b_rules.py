#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Two B-factor rules for water triage, measured on the same entries.

OLD: flag a water whose B exceeds `B_RATIO_HIGH` times the model mean B. That
rule's hit rate is ordered by how well the structure is refined, Spearman
-0.856 against the model mean B (bench/water_b_by_order.json).

NEW: flag a water whose B exceeds `B_RATIO_HIGH` times the median B of the
structure's own waters, and do not apply the criterion below 20 waters, which
is the floor the EDIAm criterion uses. This is the rule
`depverdict.refine.waters` applies.

Criteria for the new rule, fixed before measuring:

  1. its hit rate is not ordered by the model mean B: |Spearman| below 0.3,
     against the old rule's -0.856;
  2. it still selects a minority: median flagged fraction below 0.20, so that
     it is a flag and not a description of water;
  3. it can still fire: it flags at least one water in at least a third of
     entries.

Each criterion is reported as met or not met. Meeting the first while failing
the third would describe a rule that has stopped firing, not one that has
improved.

Not assessed: whether the waters a rule flags are wrong. No ground truth is
used.

Run: ./.venv/bin/python -I bench/compare_water_b_rules.py
"""
from __future__ import annotations

import json
import pathlib
import statistics
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import gemmi  # noqa: E402

from depverdict.diagnose.density import model_mean_b  # noqa: E402
from depverdict.refine import waters  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
COHORT = ROOT / "bench" / "cohort_files"
OUT = ROOT / "bench" / "water_b_rules.json"
MIN_WATERS = 20

sys.path.insert(0, str(ROOT / "bench"))
from measure_water_b_by_order import spearman  # noqa: E402


def main() -> int:
    rows = []
    for p in sorted(q for q in COHORT.glob("*.cif")
                    if not q.name.endswith("-sf.cif")):
        try:
            st = gemmi.read_structure(str(p))
            st.setup_entities()
        except Exception:
            continue
        # The rules are measured on the quantities triage uses, computed
        # here from the model. The water B is the mean b_iso of the
        # residue's non-H atoms.
        # `contacts.as_report_residues` sets `owab` to the mean over all of
        # the residue's atoms, which is the same value for a water modelled
        # as one oxygen. The model mean is `diagnose.density.model_mean_b`,
        # called here: a per-atom mean over every non-H atom. A per-residue
        # mean of polymer B would weight a glycine like a tryptophan and give
        # a different denominator from the rule the code applies.
        wb = [statistics.fmean([a.b_iso for a in r if a.element.name != "H"])
              for ch in st[0] for r in ch if waters._is_water(r.name)
              and any(a.element.name != "H" for a in r)]
        if len(wb) < MIN_WATERS:
            continue
        model_mean = model_mean_b(st)
        if not model_mean:
            continue
        water_med = statistics.median(wb)
        old_thr = waters.B_RATIO_HIGH * model_mean
        new_thr = waters.B_RATIO_HIGH * water_med
        rows.append({
            "entry": p.stem, "n_waters": len(wb),
            "resolution": st.resolution or None,
            "model_mean_b": round(model_mean, 2),
            "median_water_b": round(water_med, 2),
            "old_fraction": round(sum(1 for x in wb if x > old_thr) / len(wb), 3),
            "new_fraction": round(sum(1 for x in wb if x > new_thr) / len(wb), 3),
        })

    if not rows:
        print("no entry had enough waters; nothing measured, nothing written")
        return 1

    mb = [r["model_mean_b"] for r in rows]
    res = [r["resolution"] for r in rows if r["resolution"]]
    old = [r["old_fraction"] for r in rows]
    new = [r["new_fraction"] for r in rows]
    rho_old = spearman(mb, old)
    rho_new = spearman(mb, new)
    rho_old_r = spearman(res, [r["new_fraction"] * 0 + r["old_fraction"]
                               for r in rows if r["resolution"]])
    rho_new_r = spearman(res, [r["new_fraction"]
                               for r in rows if r["resolution"]])

    print(f"entries measured: {len(rows)}, waters: "
          f"{sum(r['n_waters'] for r in rows)}\n")
    print(f"{'':26s}{'OLD':>10s}{'NEW':>10s}")
    print(f"{'median fraction flagged':26s}{statistics.median(old):10.3f}"
          f"{statistics.median(new):10.3f}")
    print(f"{'max fraction flagged':26s}{max(old):10.3f}{max(new):10.3f}")
    print(f"{'entries flagging none':26s}{sum(1 for x in old if x == 0):10d}"
          f"{sum(1 for x in new if x == 0):10d}")
    print(f"{'entries over half':26s}{sum(1 for x in old if x > 0.5):10d}"
          f"{sum(1 for x in new if x > 0.5):10d}")
    print(f"{'rho vs model mean B':26s}{rho_old:+10.3f}{rho_new:+10.3f}")
    print(f"{'rho vs resolution':26s}{rho_old_r:+10.3f}{rho_new_r:+10.3f}")

    crit = {
        "1 not ordered by model mean B (|rho| < 0.3)": abs(rho_new) < 0.3,
        "2 still a minority (median < 0.20)": statistics.median(new) < 0.20,
        "3 can still fire (flags something in >= 1/3 of entries)":
            sum(1 for x in new if x > 0) >= len(rows) / 3,
    }
    print()
    for k, v in crit.items():
        print(f"  {'PASS' if v else 'FAIL'}  {k}")
    verdict = ("THE NEW RULE MEETS EVERY CRITERION" if all(crit.values())
               else "THE NEW RULE FAILS: "
                    + "; ".join(k for k, v in crit.items() if not v))
    print(f"\n{verdict}")

    OUT.write_text(json.dumps({
        "old_rule": f"water B > {waters.B_RATIO_HIGH} x model mean B",
        "new_rule": f"water B > {waters.B_RATIO_HIGH} x median B of this "
                    f"structure's own waters, applied only at >= "
                    f"{MIN_WATERS} waters",
        "criteria_fixed_before_measuring": list(crit),
        "n_entries": len(rows), "n_waters": sum(r["n_waters"] for r in rows),
        "old": {"median_fraction": round(statistics.median(old), 3),
                "max_fraction": round(max(old), 3),
                "entries_none": sum(1 for x in old if x == 0),
                "entries_over_half": sum(1 for x in old if x > 0.5),
                "spearman_vs_model_mean_b": round(rho_old, 3),
                "spearman_vs_resolution": round(rho_old_r, 3)},
        "new": {"median_fraction": round(statistics.median(new), 3),
                "max_fraction": round(max(new), 3),
                "entries_none": sum(1 for x in new if x == 0),
                "entries_over_half": sum(1 for x in new if x > 0.5),
                "spearman_vs_model_mean_b": round(rho_new, 3),
                "spearman_vs_resolution": round(rho_new_r, 3)},
        "criteria_met": crit,
        "verdict": verdict,
        "what_this_does_not_establish":
            "that the new rule flags the waters that are actually wrong. "
            "There is no ground truth here. It measures whether each "
            "rule's hit rate tracks how well the structure was refined, "
            "which is a property of the rule and not of the waters.",
        "per_entry": rows,
    }, indent=2) + "\n")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
