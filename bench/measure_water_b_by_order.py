#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Which entries does a B ratio against the model mean flag most heavily,
and what do they share?

The criterion measured flags a water whose B exceeds 1.8 times the model
mean B. bench/water_b_ratio.json shows that water B is not systematically
above that bar: the criterion selects a 7.3 percent tail in the median
entry. In 20 of 151 entries, however, over half the waters are flagged, so
the behaviour of the criterion depends on the entry, and this script
measures what it varies with.

The mechanism under test, stated before the measurement: the threshold is a
ratio against the model mean B. A well-ordered structure has a low and
tight polymer B distribution, so the same ratio becomes a lower absolute
bar, while its waters sit at the B that waters sit at. The criterion then
fires hardest where the data is best, as a fixed EDIAm cutoff does (see
`depverdict/refine/waters.py`).

Prediction: the fraction flagged rises as the model mean B falls, and the
entries flagging over half are the low-B, high-resolution ones.

Refutation: if the flagged fraction is uncorrelated with the model mean B
and with resolution, those entries share something else.

The verdict is taken from the Spearman correlation between the flagged
fraction and the model mean B: below -0.3 the mechanism is supported, above
0.3 the direction is inverted, and in between the mechanism is refuted and
what the entries share is recorded as unidentified.

Run: ./.venv/bin/python -I bench/measure_water_b_by_order.py

Reads bench/water_b_ratio.json and the resolutions in bench/cohort_files,
and writes bench/water_b_by_order.json.
"""
from __future__ import annotations

import json
import pathlib
import statistics
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import gemmi  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC = ROOT / "bench" / "water_b_ratio.json"
COHORT = ROOT / "bench" / "cohort_files"
OUT = ROOT / "bench" / "water_b_by_order.json"


def spearman(xs, ys) -> float:
    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2 + 1
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r
    rx, ry = rank(xs), rank(ys)
    mx, my = statistics.fmean(rx), statistics.fmean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) *
           sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else float("nan")


def main() -> int:
    if not SRC.exists():
        print(f"{SRC} is missing. Run bench/measure_water_b_ratio.py first.")
        return 2
    rows = json.loads(SRC.read_text())["per_entry"]

    for r in rows:
        p = COHORT / f"{r['entry']}.cif"
        try:
            st = gemmi.read_structure(str(p))
            r["resolution"] = st.resolution or None
        except Exception:
            r["resolution"] = None

    with_res = [r for r in rows if r["resolution"]]
    print(f"entries with a stated resolution: {len(with_res)} of {len(rows)}")

    frac = [r["fraction_flagged"] for r in rows]
    mean_b = [r["model_mean_b"] for r in rows]
    rho_b = spearman(mean_b, frac)
    rho_r = spearman([r["resolution"] for r in with_res],
                     [r["fraction_flagged"] for r in with_res])
    print(f"\nSpearman, fraction flagged against model mean B : {rho_b:+.3f}")
    print(f"Spearman, fraction flagged against resolution    : {rho_r:+.3f}")
    print("  (negative means the criterion fires harder on better data)")

    bad = [r for r in rows if r["fraction_flagged"] > 0.5]
    rest = [r for r in rows if r["fraction_flagged"] <= 0.5]
    print(f"\nthe {len(bad)} entries flagging over half their waters:")
    print(f"  model mean B  median {statistics.median([r['model_mean_b'] for r in bad]):6.2f}"
          f"   the other {len(rest)}: "
          f"{statistics.median([r['model_mean_b'] for r in rest]):6.2f}")
    br = [r["resolution"] for r in bad if r["resolution"]]
    rr = [r["resolution"] for r in rest if r["resolution"]]
    if br and rr:
        print(f"  resolution    median {statistics.median(br):6.2f} A"
              f" the other {len(rr)}: {statistics.median(rr):6.2f} A")
    print(f"  worst five: " + ", ".join(
        f"{r['entry']}({r['fraction_flagged']:.2f}, B {r['model_mean_b']:.1f}"
        + (f", {r['resolution']:.2f} A)" if r["resolution"] else ")")
        for r in sorted(bad, key=lambda r: -r["fraction_flagged"])[:5]))

    if rho_b < -0.3:
        verdict = ("THE SECOND MECHANISM IS SUPPORTED: the flagged fraction "
                   "rises as the model mean B falls, so a ratio against that "
                   "mean becomes a lower bar exactly where the model is best "
                   "ordered.")
    elif rho_b > 0.3:
        verdict = ("INVERTED: the criterion fires harder on HIGHER mean B, "
                   "which this explanation does not predict.")
    else:
        verdict = ("THE SECOND MECHANISM IS REFUTED TOO: the flagged fraction "
                   "is not ordered by the model mean B, so what the 20 "
                   "entries share is still unidentified and must be reported "
                   "as unknown.")
    print(f"\n{verdict}")

    OUT.write_text(json.dumps({
        "mechanism": "a ratio against the model mean B becomes a lower "
                     "absolute bar in a well-ordered structure, while its "
                     "waters sit at the B waters sit at",
        "prediction": "flagged fraction rises as model mean B falls",
        "n_entries": len(rows),
        "n_with_resolution": len(with_res),
        "spearman_frac_vs_model_mean_b": round(rho_b, 3),
        "spearman_frac_vs_resolution": round(rho_r, 3),
        "n_flagging_over_half": len(bad),
        "median_model_mean_b_flagging_over_half":
            round(statistics.median([r["model_mean_b"] for r in bad]), 2),
        "median_model_mean_b_rest":
            round(statistics.median([r["model_mean_b"] for r in rest]), 2),
        "median_resolution_flagging_over_half":
            round(statistics.median(br), 2) if br else None,
        "median_resolution_rest": round(statistics.median(rr), 2) if rr else None,
        "verdict": verdict,
        "what_this_does_not_establish":
            "that a flagged water is correctly modelled. A correlation "
            "between a threshold's hit rate and a structure's order says the "
            "threshold tracks order; it does not say which waters are real.",
        "per_entry": sorted(rows, key=lambda r: -r["fraction_flagged"]),
    }, indent=2) + "\n")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
