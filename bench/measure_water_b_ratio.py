#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Is water B systematically above the model mean B, and by how much?

The criterion measured flags a water whose B exceeds `waters.B_RATIO_HIGH`
(1.8) times the model mean B. The model mean is a per-atom mean over every
non-hydrogen atom, so polymer atoms dominate it. Water triage in the
package applies the same factor to the median B of the entry's own waters,
and this measurement, with bench/measure_water_b_by_order.py, is the
evidence for that choice.

The mechanism under test, stated before the measurement: if water B is
systematically higher than polymer B by more than that factor, the
criterion fires on essentially every water and measures whether an atom is
a water rather than whether that water is suspect.

Prediction, if the mechanism holds: across entries, the median water B
divided by the model mean B sits above 1.8 for most entries, and the
fraction of waters flagged is near 1 rather than a small tail.

Refutation: if the ratio straddles 1.8, or the flagged fraction is a modest
tail, the threshold selects a minority, and the high flagged fraction of
entry 1RMT is a property of that entry rather than of the criterion.

The verdict is taken from the median flagged fraction: above 0.5 the
mechanism is supported, above 0.2 it is partially supported, and otherwise
it is refuted.

Entries with fewer than 20 waters are skipped. No refinement and no maps
are needed: B factors are in the coordinate files.

Run: ./.venv/bin/python -I bench/measure_water_b_ratio.py

Reads bench/cohort_files and writes bench/water_b_ratio.json.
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
OUT = ROOT / "bench" / "water_b_ratio.json"
MIN_WATERS = 20          # the same floor the EDIAm criterion requires


def main() -> int:
    rows = []
    models = sorted(p for p in COHORT.glob("*.cif")
                    if not p.name.endswith("-sf.cif"))
    skipped = {"unreadable": 0, "too_few_waters": 0}
    for p in models:
        try:
            st = gemmi.read_structure(str(p))
            st.setup_entities()
        except Exception:
            skipped["unreadable"] += 1
            continue
        wb, pb = [], []
        for ch in st[0]:
            for r in ch:
                vals = [a.b_iso for a in r if a.element.name != "H"]
                if not vals:
                    continue
                if waters._is_water(r.name):
                    wb.append(statistics.fmean(vals))
                else:
                    pb.extend(vals)
        if len(wb) < MIN_WATERS or not pb:
            skipped["too_few_waters"] += 1
            continue
        # `model_mean_b` is the function whose value water triage is given:
        # a per-atom mean over every non-H atom, waters included.
        model_mean = model_mean_b(st)
        polymer_mean = statistics.fmean(pb)
        med = statistics.median(wb)
        thr = waters.B_RATIO_HIGH * model_mean
        rows.append({
            "entry": p.stem, "n_waters": len(wb),
            "model_mean_b": round(model_mean, 2),
            "polymer_mean_b": round(polymer_mean, 2),
            "median_water_b": round(med, 2),
            "ratio_median_water_over_model_mean": round(med / model_mean, 3),
            "ratio_median_water_over_polymer_mean": round(med / polymer_mean, 3),
            "threshold": round(thr, 2),
            "fraction_flagged": round(sum(1 for x in wb if x > thr) / len(wb), 3),
        })

    if not rows:
        print("NO ENTRY had enough waters. Nothing is written and nothing is "
              "established about the criterion.")
        return 1

    ratios = [r["ratio_median_water_over_model_mean"] for r in rows]
    fracs = [r["fraction_flagged"] for r in rows]
    above = sum(1 for x in ratios if x > waters.B_RATIO_HIGH)

    print(f"entries examined : {len(models)}")
    print(f"entries measured : {len(rows)}  "
          f"(skipped: {skipped['too_few_waters']} with under {MIN_WATERS} "
          f"waters, {skipped['unreadable']} unreadable)")
    print(f"waters in total  : {sum(r['n_waters'] for r in rows)}")
    print()
    print(f"median water B / model mean B:")
    print(f"  median {statistics.median(ratios):.3f}  "
          f"min {min(ratios):.3f}  max {max(ratios):.3f}")
    print(f"  above the {waters.B_RATIO_HIGH} threshold: {above} of "
          f"{len(rows)} entries ({100 * above / len(rows):.1f}%)")
    print()
    print(f"fraction of each entry's waters flagged by high_b:")
    print(f"  median {statistics.median(fracs):.3f}  "
          f"min {min(fracs):.3f}  max {max(fracs):.3f}")
    print(f"  entries flagging over half their waters: "
          f"{sum(1 for x in fracs if x > 0.5)} of {len(rows)}")
    print(f"  entries flagging none: {sum(1 for x in fracs if x == 0)}")

    # The verdict is derived from the median flagged fraction.
    med_ratio = statistics.median(ratios)
    med_frac = statistics.median(fracs)
    if med_frac > 0.5:
        verdict = ("THE MECHANISM IS SUPPORTED: the criterion flags more than "
                   "half the waters in the median entry, so it is describing "
                   "waters rather than suspect waters.")
    elif med_frac > 0.2:
        verdict = ("PARTIALLY SUPPORTED: the criterion flags a large minority "
                   "in the median entry, which is more than a tail and less "
                   "than everything.")
    else:
        verdict = ("THE MECHANISM IS REFUTED: the criterion selects a modest "
                   "tail in the median entry, so the 1RMT result is a "
                   "property of that entry and not of the threshold.")
    print()
    print(verdict)

    OUT.write_text(json.dumps({
        "mechanism": "B_RATIO_HIGH compares a water's B against the MODEL "
                     "mean B, which polymer atoms dominate, while water B is "
                     "systematically higher",
        "prediction": "median water B / model mean B above "
                      f"{waters.B_RATIO_HIGH} for most entries, and a flagged "
                      "fraction near 1 rather than a tail",
        "threshold_tested": waters.B_RATIO_HIGH,
        "min_waters": MIN_WATERS,
        "n_entries_examined": len(models),
        "n_entries_measured": len(rows),
        "n_waters": sum(r["n_waters"] for r in rows),
        "median_ratio_water_over_model_mean": round(med_ratio, 3),
        "median_ratio_water_over_polymer_mean": round(statistics.median(
            [r["ratio_median_water_over_polymer_mean"] for r in rows]), 3),
        "entries_with_ratio_above_threshold": above,
        "median_fraction_flagged": round(med_frac, 3),
        "entries_flagging_over_half": sum(1 for x in fracs if x > 0.5),
        "entries_flagging_none": sum(1 for x in fracs if x == 0),
        "verdict": verdict,
        "what_this_does_not_establish":
            "that any flagged water is correctly modelled. It establishes "
            "what the criterion selects, not whether the selection is right.",
        "per_entry": rows,
    }, indent=2) + "\n")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
