#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Is the new B rule's residual correlation real, or an artefact of ties?

bench/water_b_rules.json records, for the new water B rule, a Spearman
correlation of -0.388 between an entry's flagged fraction and its model mean
B, against a criterion of |rho| < 0.3 that was fixed before the measurement.
The new rule flags nothing in a majority of entries, and a rank correlation
over a variable that is tied at zero for most of its values is dominated by
how those ties are ranked. The statistic is therefore examined before the
figure is interpreted.

Two quantities are measured, and neither changes the criterion:

  1. how many entries tie at zero, which bounds what Spearman can mean here;
  2. the same correlation among the entries where the rule fires, which is
     where a real dependence would still show.

The verdict is derived from both. Where the tied entries are a majority and
the correlation among the firing entries is below 0.3 in magnitude, the
criterion is recorded as mis-specified for a rule that mostly does not
fire. Where the firing entries show no dependence and the ties are not a
majority, the pooled figure is recorded as unexplained. Where the firing
entries still show a dependence, the rule's hit rate is recorded as ordered
by the model mean B.

Reads bench/water_b_rules.json, written by bench/compare_water_b_rules.py,
and writes bench/new_b_rule_residual.json.

Run: ./.venv/bin/python -I bench/measure_new_b_rule_residual.py
"""
from __future__ import annotations

import json
import pathlib
import statistics
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from measure_water_b_by_order import spearman  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC = ROOT / "bench" / "water_b_rules.json"
OUT = ROOT / "bench" / "new_b_rule_residual.json"


def main() -> int:
    if not SRC.exists():
        print(f"{SRC} is missing. Run bench/compare_water_b_rules.py first.")
        return 2
    d = json.loads(SRC.read_text())
    rows = d["per_entry"]

    zero_new = [r for r in rows if r["new_fraction"] == 0]
    live = [r for r in rows if r["new_fraction"] > 0]
    zero_old = [r for r in rows if r["old_fraction"] == 0]
    print(f"entries: {len(rows)}")
    print(f"  new rule flags nothing in {len(zero_new)} "
          f"({100 * len(zero_new) / len(rows):.1f}%), so that many tie at 0")
    print(f"  old rule flags nothing in {len(zero_old)} "
          f"({100 * len(zero_old) / len(rows):.1f}%)")

    rho_live_new = spearman([r["model_mean_b"] for r in live],
                            [r["new_fraction"] for r in live])
    live_old = [r for r in rows if r["old_fraction"] > 0]
    rho_live_old = spearman([r["model_mean_b"] for r in live_old],
                            [r["old_fraction"] for r in live_old])
    print(f"\namong the entries where each rule FIRES:")
    print(f"  new rule, n={len(live):3d}  rho vs model mean B "
          f"{rho_live_new:+.3f}")
    print(f"  old rule, n={len(live_old):3d}  rho vs model mean B "
          f"{rho_live_old:+.3f}")

    print(f"\nmodel mean B, where each rule fires against where it does not:")
    print(f"  new rule fires   median {statistics.median([r['model_mean_b'] for r in live]):6.2f}"
          f"  silent median {statistics.median([r['model_mean_b'] for r in zero_new]):6.2f}")

    ties_dominate = len(zero_new) > len(rows) / 2
    live_clean = abs(rho_live_new) < 0.3
    if ties_dominate and live_clean:
        verdict = ("THE CRITERION WAS MIS-SPECIFIED, not failed: "
                   f"{len(zero_new)} of {len(rows)} entries tie at zero, and "
                   f"among the {len(live)} where the rule fires the "
                   f"correlation is {rho_live_new:+.3f}. A rank correlation "
                   f"over a mostly-tied variable does not measure what the "
                   f"criterion was asking.")
    elif live_clean:
        verdict = ("The correlation is absent where the rule fires "
                   f"({rho_live_new:+.3f}) and the ties do not dominate, so "
                   f"the pooled figure is doing something else; unexplained.")
    else:
        verdict = ("THE NEW RULE CARRIES THE OLD DEFECT IN WEAKER FORM: "
                   f"among the {len(live)} entries where it fires, its hit "
                   f"rate is still ordered by the model mean B at "
                   f"{rho_live_new:+.3f}.")
    print(f"\n{verdict}")

    OUT.write_text(json.dumps({
        "question": "is the new rule's -0.388 a real dependence or a tie "
                    "artefact",
        "criterion_not_changed": "|Spearman| < 0.3 against the model mean B, "
                                 "as fixed in compare_water_b_rules.py",
        "n_entries": len(rows),
        "n_entries_new_rule_silent": len(zero_new),
        "n_entries_old_rule_silent": len(zero_old),
        "pooled_rho_new": d["new"]["spearman_vs_model_mean_b"],
        "live_subset_rho_new": round(rho_live_new, 3),
        "live_subset_n_new": len(live),
        "live_subset_rho_old": round(rho_live_old, 3),
        "live_subset_n_old": len(live_old),
        "median_model_mean_b_where_new_fires":
            round(statistics.median([r["model_mean_b"] for r in live]), 2),
        "median_model_mean_b_where_new_silent":
            round(statistics.median([r["model_mean_b"] for r in zero_new]), 2),
        "verdict": verdict,
        "what_this_does_not_establish":
            "that the new rule flags the right waters. No ground truth for a "
            "modelled water exists in this cohort.",
    }, indent=2) + "\n")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
