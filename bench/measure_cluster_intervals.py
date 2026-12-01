#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Intervals whose resampling unit is the entry, not the ligand.

Ligands in one structure are not independent observations of this method.
They share a map, a resolution, a solvent content, a refinement protocol and
often a chemotype, so a Wilson interval over pooled ligands is computed on a
sample size the experiment does not have, and it is too narrow by however
much the outcome clusters. Capping the number of ligands taken per entry
bounds how far one structure can dominate a point estimate. It does not make
the remaining ligands independent.

So the resampling unit here is the entry: each replicate draws entries with
replacement, pools whatever ligands those entries contributed, and computes
the statistic on the pool. The spread across replicates then carries the
within-entry correlation instead of assuming it away.

Both intervals are reported, the entry-resampled one and the pooled Wilson
one. The ratio of their widths is the design effect, which measures what the
independence assumption contributes to the pooled interval.

    ./.venv/bin/python -I bench/measure_cluster_intervals.py [record.json]

Writes bench/cluster_intervals.json. Reads a saved record of
`bench/benchmark_ligand_rscc.py` (default `bench/ligand_rscc.json`) and
computes nothing from the structures, so it runs over any such record.
"""
from __future__ import annotations

import json
import math
import pathlib
import random
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT = ROOT / "bench" / "ligand_rscc.json"
OUT = ROOT / "bench" / "cluster_intervals.json"
REPLICATES = 4000
SEED = 20261107


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def cluster_bootstrap(by_entry, replicates=REPLICATES, seed=SEED):
    """Point estimate, 95% interval and design effect, resampling entries
    with replacement. Returned as a dict.

    `by_entry` maps an entry id to (k, n) for that entry. A replicate that
    draws a pool of zero is excluded from the percentiles and counted in
    `replicates_empty`: with few entries it can happen, and the record then
    states how many replicates the interval rests on.
    """
    entries = sorted(by_entry)
    k_tot = sum(by_entry[e][0] for e in entries)
    n_tot = sum(by_entry[e][1] for e in entries)
    if not entries or n_tot == 0:
        return {"point": None, "ci95": [None, None], "n_entries": len(entries),
                "n_units": n_tot, "replicates": 0,
                "why": "no entry contributed a unit, so nothing was resampled"}
    rng = random.Random(seed)
    vals, empty = [], 0
    for _ in range(replicates):
        k = n = 0
        for _ in entries:
            e = entries[rng.randrange(len(entries))]
            k += by_entry[e][0]
            n += by_entry[e][1]
        if n == 0:
            empty += 1
            continue
        vals.append(k / n)
    vals.sort()

    def q(f):
        return round(vals[min(len(vals) - 1, int(f * (len(vals) - 1)))], 4)

    w = wilson(k_tot, n_tot)
    cl = [q(0.025), q(0.975)]
    deff = (round((cl[1] - cl[0]) / (w[1] - w[0]), 3)
            if (w[0] is not None and w[1] - w[0] > 0) else None)
    rates = sorted(by_entry[e][0] / by_entry[e][1] for e in entries
                   if by_entry[e][1])
    return {"point": round(k_tot / n_tot, 4),
            "ci95": cl,
            "per_entry_rate_min": round(rates[0], 4) if rates else None,
            "per_entry_rate_median": (round(rates[len(rates) // 2], 4)
                                      if rates else None),
            "per_entry_rate_max": round(rates[-1], 4) if rates else None,
            "entries_at_the_extreme": sum(1 for r in rates
                                          if r in (0.0, 1.0)),
            "ci95_wilson_pooled": w,
            "design_effect_width_ratio": deff,
            "n_entries": len(entries),
            "n_units": n_tot,
            "replicates": len(vals),
            "replicates_empty": empty,
            "per_entry": {e: {"k": by_entry[e][0], "n": by_entry[e][1]}
                          for e in entries}}


def group(rows, predicate):
    out = {}
    for r in rows:
        e = r["entry"]
        k, n = out.get(e, (0, 0))
        out[e] = (k + int(bool(predicate(r))), n + 1)
    return out


def main() -> int:
    src = (pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1
           else DEFAULT)
    if not src.exists():
        print(f"  no benchmark record at {src}")
        print("  NOT A PASS: nothing was resampled.")
        return 2
    rec = json.loads(src.read_text())
    b = rec["arm_b_displacement"]
    verdict = b["blocker_verdict"]

    sens = group(b["rows_displaced"], lambda r: r["verdict"] == verdict)
    false_b = group(b["rows_in_place"], lambda r: r["verdict"] == verdict)

    out = {"source": src.name,
           "replicates_requested": REPLICATES,
           "seed": SEED,
           "resampling_unit": "entry",
           "why": ("ligands within one structure share a map, a resolution "
                   "and often a chemotype, so they are not independent "
                   "observations of this method. The per-entry cap bounds "
                   "how far one structure can dominate a point estimate and "
                   "does not make its ligands independent."),
           "sensitivity_displaced": cluster_bootstrap(sens),
           "false_blocker_rate_in_place": cluster_bootstrap(false_b)}
    OUT.write_text(json.dumps(out, indent=1))

    for name in ("sensitivity_displaced", "false_blocker_rate_in_place"):
        r = out[name]
        print(f"  {name}")
        print(f"    point {r['point']}  over {r['n_units']} ligand(s) in "
              f"{r['n_entries']} entry(s)")
        print(f"    entry-resampled 95% {r['ci95']}")
        print(f"    pooled Wilson   95% {r['ci95_wilson_pooled']}  "
              f"(assumes every ligand is an independent observation)")
        print(f"    width ratio {r['design_effect_width_ratio']}")
        print(f"    per-entry rate min {r['per_entry_rate_min']} "
              f"median {r['per_entry_rate_median']} "
              f"max {r['per_entry_rate_max']}, "
              f"{r['entries_at_the_extreme']} of {r['n_entries']} "
              f"entries at 0 or 1")
    print(f"\n  wrote {OUT}")
    print("  WHAT THIS DOES NOT DO: it does not change any point estimate, "
          "and it does not address the entries themselves being a "
          "convenience sample of PDB-REDO. It replaces an interval computed "
          "on a sample size the experiment does not have.")
    print("  AND ITS OWN LIMIT: a percentile cluster bootstrap over a few "
          "dozen clusters under-covers, more so when most clusters sit at "
          "0 or 1, which is reported above as entries_at_the_extreme. A "
          "narrower interval than the pooled one is therefore not evidence "
          "that the pooling was harmless.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
