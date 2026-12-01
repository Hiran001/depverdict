#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The flagged-versus-unflagged association, estimated within entries.

The pooled estimate divides every flagged residue in the cohort by every
unflagged one, so it treats 198,127 residues as independent observations.
They are not: they come from 220 entries, and residues in one entry share
its resolution, its refinement protocol, its solvent content, its B-factor
distribution and its map quality. A pooled ratio is therefore a descriptive
summary of this cohort and its interval is narrower than the design
supports. It is also dominated by the largest entries.

Three quantities are computed, all clustered on the entry:

1. The within-entry contrast. For every entry carrying at least one flagged
   and one unflagged residue with a fit value, the difference between its own
   flagged and unflagged poor fractions. Each entry contributes once, so no
   entry's size decides the answer, and the comparison is between residues
   that shared a crystal, a dataset and a refinement.

2. Entry-resampled uncertainty. A bootstrap over entries rather than over
   residues, which is the unit that is plausibly exchangeable here. The seed
   is fixed and recorded.

3. Sensitivity to the threshold. The same quantities at alternative cuts,
   for the Ramachandran arm and the any-flag arm. Applying one cut to both
   groups does not preserve their ratio or their ordering, so the
   alternatives are computed and recorded.

Scope. The arms are not matched: a flagged residue and an unflagged one
differ in residue type, solvent exposure, occupancy, displacement parameters
and local environment, and clustering on the entry removes only the
between-entry part of that. The estimate is an association and not a causal
effect. It does not show that a flag is correct or that poor fit makes a
flag correct.

On an empty cache: NOT A PASS. With no parsable report the script writes a
record saying so and exits 2. An absent cohort establishes nothing about the
association.

    ./.venv/bin/python -I bench/benchmark_entry_clustered.py
"""
from __future__ import annotations

import gzip
import json
import math
import pathlib
import random
import statistics
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from depverdict.diagnose.valreport import ValidationReport      # noqa: E402

CACHE = ROOT / "bench" / "reports"
OUT = ROOT / "bench" / "entry_clustered.json"

# The pre-registered cut and the alternatives the sensitivity arm uses. The
# record states the registered cut under `registered_cut`.
REGISTERED = (0.70, 2.0)
ALTERNATIVES = ((0.60, 2.5), (0.80, 1.5), (0.70, 3.0), (0.65, 2.0))
FLAGS = ("ramachandran", "rotamer", "clash")
# Fixed so the interval is reproducible. Recorded in the output.
SEED = 20261110
BOOTSTRAP = 2000


def is_poor(rscc, rsrz, rscc_lt, rsrz_gt) -> bool:
    return ((rscc is not None and rscc < rscc_lt) or
            (rsrz is not None and rsrz > rsrz_gt))


def read_cohort() -> tuple:
    """Per-entry residue rows, and the denominator that was comparable.

    Returns (rows, counts). `counts` separates the reports that parsed from
    the ones that supplied at least one residue carrying RSCC or RSRZ. The
    two differ, and the difference is systematic: an entry whose validation
    run did not attempt the electron-density step lists no `xtriage,eds` in
    `attemptedValidationSteps` and carries no `DCC_R`, so it contributes
    nothing to either arm. Counting it would print a denominator larger than
    the set compared.
    """
    files = sorted(CACHE.glob("*.xml.gz"))
    tmp = ROOT / "bench" / "_tmp_entry_clustered.xml"
    out = []
    parsed = 0
    supplied_none = []
    for f in files:
        try:
            tmp.write_bytes(gzip.decompress(f.read_bytes()))
            rows = ValidationReport(str(tmp)).residues()
        except Exception:                                   # noqa: BLE001
            continue
        parsed += 1
        rs = []
        for r in rows:
            rscc, rsrz = r.get("rscc"), r.get("rsrz")
            if rscc is None and rsrz is None:
                continue
            reasons = []
            if r.get("rama") == "OUTLIER":
                reasons.append("ramachandran")
            if r.get("rota") == "OUTLIER":
                reasons.append("rotamer")
            if r.get("n_clashes"):
                reasons.append("clash")
            rs.append((tuple(reasons), rscc, rsrz))
        if rs:
            out.append({"entry": f.name.split(".")[0], "residues": rs})
        else:
            supplied_none.append(f.name.split(".")[0])
    tmp.unlink(missing_ok=True)
    return out, {
        "cached_files": len(files),
        "reports_parsed": parsed,
        "entries_supplying_a_fit_value": len(out),
        "entries_supplying_none": len(supplied_none),
        "entries_supplying_none_examples": sorted(supplied_none)[:8],
        "why_some_supply_none": (
            "their validation run did not attempt the electron-density "
            "step, which the report records in `attemptedValidationSteps`, "
            "and they carry no `DCC_R`. They are therefore a systematically "
            "different subset and not a random one, so every figure here is "
            "over the entries that supplied a fit value and that number is "
            "printed beside it."),
    }


def per_entry(cohort: list, flag: str, cut) -> list:
    """One row per entry that can supply the contrast for `flag`."""
    rscc_lt, rsrz_gt = cut
    rows = []
    for e in cohort:
        fp = fn = up = un = 0
        for reasons, rscc, rsrz in e["residues"]:
            poor = is_poor(rscc, rsrz, rscc_lt, rsrz_gt)
            if flag == "any":
                hit = bool(reasons)
            else:
                hit = flag in reasons
            if hit:
                fn += 1
                fp += poor
            elif not reasons:
                un += 1
                up += poor
        # Both arms must be present. An entry with no flagged residue of this
        # class supplies no contrast, and counting it as a zero difference
        # would dilute the estimate with entries that could not have shown
        # one.
        if fn and un:
            rows.append({"entry": e["entry"],
                         "flagged_poor": fp, "flagged_n": fn,
                         "unflagged_poor": up, "unflagged_n": un,
                         "difference": fp / fn - up / un,
                         "ratio": ((fp / fn) / (up / un))
                                  if up else None})
    return rows


def boot(values: list, rng: random.Random, n: int = BOOTSTRAP) -> dict:
    """Percentile interval on the mean, resampling the entries."""
    if len(values) < 2:
        return {"available": False,
                "why": f"{len(values)} entry/entries supply the contrast, "
                       f"so no interval over entries is defined"}
    means = []
    for _ in range(n):
        s = [values[rng.randrange(len(values))] for _ in values]
        means.append(sum(s) / len(s))
    means.sort()
    mean = sum(values) / len(values)
    lo = means[int(0.025 * n)]
    hi = means[min(n - 1, int(0.975 * n))]
    return {"available": True,
            "mean": round(mean, 4),
            "lo": round(lo, 4),
            "hi": round(hi, 4),
            "mean_4dp": f"{mean:+.4f}",
            "lo_4dp": f"{lo:+.4f}",
            "hi_4dp": f"{hi:+.4f}",
            "n_entries": len(values), "resamples": n}


def arm(cohort: list, flag: str, cut, rng: random.Random) -> dict:
    rows = per_entry(cohort, flag, cut)
    diffs = [r["difference"] for r in rows]
    ratios = [r["ratio"] for r in rows if r["ratio"] is not None]
    fp = sum(r["flagged_poor"] for r in rows)
    fn = sum(r["flagged_n"] for r in rows)
    up = sum(r["unflagged_poor"] for r in rows)
    un = sum(r["unflagged_n"] for r in rows)
    return {
        "flag": flag,
        "cut": {"rscc_lt": cut[0], "rsrz_gt": cut[1]},
        "entries_supplying_the_contrast": len(rows),
        "entries_in_cohort": len(cohort),
        "within_entry_difference": boot(diffs, rng),
        "per_entry_ratio": ({
            "median": round(statistics.median(ratios), 3),
            "q1": round(statistics.quantiles(ratios, n=4)[0], 3),
            "q3": round(statistics.quantiles(ratios, n=4)[2], 3),
            "median_2dp": f"{statistics.median(ratios):.2f}",
            "q1_2dp": f"{statistics.quantiles(ratios, n=4)[0]:.2f}",
            "q3_2dp": f"{statistics.quantiles(ratios, n=4)[2]:.2f}",
            "n_entries": len(ratios)}
            if len(ratios) >= 4 else
            {"available": False,
             "why": f"{len(ratios)} entry/entries have a non-zero unflagged "
                    f"rate, so no quartiles are defined"}),
        "pooled_over_these_entries": {
            "flagged_rate": round(fp / fn, 4) if fn else None,
            "unflagged_rate": round(up / un, 4) if un else None,
            "ratio": round((fp / fn) / (up / un), 3) if fn and un and up
                     else None,
            "ratio_2dp": (f"{(fp / fn) / (up / un):.2f}"
                          if fn and un and up else None),
            "note": "the pooled value over the SAME entries, for comparison "
                    "with the clustered one. It weights an entry by its "
                    "size and is descriptive.",
        },
    }


def main() -> int:
    cohort, counts = read_cohort()
    if not cohort:
        OUT.write_text(json.dumps({
            "measured": False,
            "why": f"no parsable validation report in {CACHE}, so the "
                   f"association was not estimated. NOT a finding that there "
                   f"is none."}, indent=2))
        print(f"wrote {OUT}: NOT MEASURED, empty cohort")
        return 2

    rng = random.Random(SEED)
    out = {
        "measured": True,
        "denominator": counts,
        "entries_supplying_a_fit_value": len(cohort),
        "residues_with_a_fit_value": sum(len(e["residues"]) for e in cohort),
        "seed": SEED,
        "registered_cut": {"rscc_lt": REGISTERED[0],
                           "rsrz_gt": REGISTERED[1]},
        "registered": {},
        "sensitivity": [],
        "what_this_establishes": __doc__.strip(),
    }
    for flag in ("ramachandran", "rotamer", "clash", "any"):
        out["registered"][flag] = arm(cohort, flag, REGISTERED, rng)
    for cut in ALTERNATIVES:
        out["sensitivity"].append(
            {"cut": {"rscc_lt": cut[0], "rsrz_gt": cut[1]},
             "arms": {flag: arm(cohort, flag, cut, rng)
                      for flag in ("ramachandran", "any")}})

    OUT.write_text(json.dumps(out, indent=2))
    print(f"  cached files {counts['cached_files']}, parsed "
          f"{counts['reports_parsed']}, supplying a fit value "
          f"{counts['entries_supplying_a_fit_value']}, supplying none "
          f"{counts['entries_supplying_none']}")
    print(f"  {'flag':14} {'entries':>8} {'within-entry diff':>26} "
          f"{'per-entry ratio':>22} {'pooled ratio':>13}")
    for flag, a in out["registered"].items():
        d = a["within_entry_difference"]
        r = a["per_entry_ratio"]
        ds = (f"{d['mean_4dp']} [{d['lo_4dp']}, {d['hi_4dp']}]"
              if d.get("available") else "not defined")
        rs = (f"{r['median_2dp']} ({r['q1_2dp']}-{r['q3_2dp']})"
              if r.get("median_2dp") is not None else "not defined")
        print(f"  {flag:14} {a['entries_supplying_the_contrast']:8} "
              f"{ds:>26} {rs:>22} "
              f"{str(a['pooled_over_these_entries']['ratio']):>13}")
    print()
    print("  sensitivity, Ramachandran arm:")
    for s in out["sensitivity"]:
        a = s["arms"]["ramachandran"]
        d = a["within_entry_difference"]
        print(f"    RSCC<{s['cut']['rscc_lt']} or RSRZ>{s['cut']['rsrz_gt']}"
              f"  within-entry {d.get('mean')}  pooled ratio "
              f"{a['pooled_over_these_entries']['ratio']}")
    print(f"\n  wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
