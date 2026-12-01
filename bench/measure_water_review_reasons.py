#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Why does water triage flag the fraction it flags, and on what evidence?

A decomposition of one entry's verdicts by the criterion that produced
them, so that a review rate can be attributed to its reasons. It is not a
benchmark. The entry is the one `tests/refine_fixture.json` names under
`chosen_for_waters`, and its map comes from a zero-cycle REFMAC run.

Scope of the last block. Water B is listed for the waters whose evidence
carries one, which triage records for a water flagged on B. The ratio
printed there is `B_RATIO_HIGH` times the model mean B; triage itself
compares with the median B of the entry's own waters.

Prints to standard output and writes nothing.
Run: ./.venv/bin/python -I bench/measure_water_review_reasons.py
"""
from __future__ import annotations

import collections
import json
import pathlib
import statistics
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from depverdict.refine import refmac, waters          # noqa: E402
from depverdict.refine.run import review_waters       # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
fx = json.loads((ROOT / "tests" / "refine_fixture.json").read_text())
fx = fx["chosen_for_waters"]
print(f"entry {fx['entry']}: {fx['n_atoms']} atoms, {fx['n_waters']} waters")

with tempfile.TemporaryDirectory() as td:
    m = refmac.run(fx["model"], fx["sf"], str(pathlib.Path(td) / "maps"),
                   ncyc=0)
    r = review_waters(fx["model"], maps=m["hklout"])

v = r["verdicts"]
print(f"\nverdicts: " + ", ".join(
    f"{k}={r['summary'][k.lower()]}" for k in ("KEEP", "REVIEW", "REMOVE")))

print("\nREASONS, counted over every water (a water may carry several):")
c = collections.Counter(x for w in v for x in w["reasons"])
for name, n in c.most_common():
    print(f"  {name:42s} {n:5d}  {100 * n / len(v):5.1f}% of waters")

print("\nREASONS, counted over the waters that are NOT KEEP:")
nk = [w for w in v if w["verdict"] != "KEEP"]
c2 = collections.Counter(x for w in nk for x in w["reasons"])
for name, n in c2.most_common():
    print(f"  {name:42s} {n:5d}  {100 * n / max(len(nk), 1):5.1f}% of those")

print("\nSOLE reason, for waters carrying exactly one:")
c3 = collections.Counter(w["reasons"][0] for w in nk if len(w["reasons"]) == 1)
for name, n in c3.most_common():
    print(f"  {name:42s} {n:5d}")
print(f"  (waters with more than one reason: "
      f"{sum(1 for w in nk if len(w['reasons']) > 1)})")

print("\nDISTRIBUTIONS, so a threshold can be compared with the data:")
b = [w["evidence"]["b_iso"] for w in v if "b_iso" in w["evidence"]]
mb = next((w["evidence"]["model_mean_b"] for w in v
           if "model_mean_b" in w["evidence"]), None)
s2 = [w["evidence"]["map_2fofc_sigma"] for w in v
      if "map_2fofc_sigma" in w["evidence"]]
if b:
    print(f"  water B      n={len(b):4d} median {statistics.median(b):6.2f} "
          f"min {min(b):6.2f} max {max(b):6.2f}")
if mb is not None:
    print(f"  model mean B {mb:6.2f}; the high_b threshold is "
          f"{waters.B_RATIO_HIGH} x that = {waters.B_RATIO_HIGH * mb:.2f}")
    if b:
        over = sum(1 for x in b if x > waters.B_RATIO_HIGH * mb)
        print(f"               {over} of {len(b)} waters exceed it "
              f"({100 * over / len(b):.1f}%)")
if s2:
    q = statistics.quantiles(s2, n=10)
    print(f"  2mFo-DFc sigma n={len(s2):4d} median "
          f"{statistics.median(s2):5.2f} decile-1 {q[0]:5.2f} "
          f"min {min(s2):5.2f} max {max(s2):5.2f}")
    under = sum(1 for x in s2 if x < 1.0)
    print(f"               {under} of {len(s2)} below the 1.0 sigma "
          f"threshold ({100 * under / len(s2):.1f}%)")
