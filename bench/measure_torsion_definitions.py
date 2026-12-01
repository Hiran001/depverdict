#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Two measurements about side-chain torsions, written to one record.

**1. The torsion definitions, checked against the evaluator.** A torsion is
a name for four atoms in order, and the wrong order gives a value that is
plausible and wrong. `rotamer_lib.CHI_ATOMS` states the four atoms
explicitly and `molprobity.rotalyze` prints its own values, so every
computed value has an independently produced one to compare against, on the
same model and for the same residue. Two values agree when they are within
1 degree, and the script exits 1 if any pair disagrees.

**2. Whether the bundled distributions could serve as a source of
proposals.** The Richardson distributions shipped with Coot inside a CCP4
release are a snapshot, and a current MolProbity scores against a later
library. The question is whether a threshold on the snapshot would
reproduce the evaluator's verdicts, because that is what a proposal layer
built on it would need. The two quantities are not on one scale and are not
compared as values. What is measured is separation: the area under the
curve over every outlier/non-outlier pair, and the range of the table value
on each side. A threshold reproduces the evaluator on an entry only where
the two ranges are disjoint, and the record states which case was found
(`separation.ranges_overlap`).

The shipped decision does not use the distributions to propose a
conformation, whichever way the separation comes out. It takes candidate
conformations from the NCS copies of the model under examination and uses
the distributions for one thing only, the number of torsions a component
has. The reason is the size of the measurement rather than its direction:
one entry and a few tens of positives do not validate a threshold, and a
library snapshot is a dated input, while the copies of the model are the
model's own evidence. This script is the only caller of the table's
`percent_of_max` and `provenance` methods, and it measures a property of
the data rather than forming a step in the decision.

Usage:
  ./.venv/bin/python -I bench/measure_torsion_definitions.py MODEL.cif

Writes bench/torsion_definitions.json unless --out names another path.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

import gemmi                                                   # noqa: E402
from depverdict.geometry import rotamer                           # noqa: E402
from depverdict.geometry import rotamer_lib as RL                 # noqa: E402

OUT = HERE / "torsion_definitions.json"
TOL_DEG = 1.0


def sha(p) -> str:
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()[:16]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    model = pathlib.Path(a.model)
    if not model.exists():
        print(f"{model} is absent. NOT A PASS: nothing was measured.")
        return 2
    try:
        ev = rotamer.evaluate(str(model))
    except rotamer.EvaluatorFailed as e:
        print(f"{e}\nNOT A PASS: nothing was measured.")
        return 2
    rows = ev["rows"]

    st = gemmi.read_structure(str(model))
    st.setup_entities()

    agree = dis = absent = 0
    worst = []
    scored = 0
    for ch in st[0]:
        for res in ch:
            comp = res.name.strip().upper()
            icode = (res.seqid.icode or "").strip()
            for k in [k for k in rows
                      if k[0] == ch.name and k[1] == res.seqid.num
                      and k[2] == icode and k[4] == comp]:
                mine = RL.chis(res, k[3])
                if mine is None:
                    continue
                scored += 1
                for i, (x, y) in enumerate(zip(mine, rows[k]["chis"])):
                    if x is None or y is None:
                        absent += 1
                        continue
                    d = abs(x - y)
                    d = min(d, 360.0 - d)
                    if d <= TOL_DEG:
                        agree += 1
                    else:
                        dis += 1
                        worst.append({"chain": ch.name,
                                      "seqid": res.seqid.num,
                                      "altloc": k[3], "comp": comp,
                                      "chi": i + 1, "mine": round(x, 2),
                                      "evaluator": y,
                                      "delta_deg": round(d, 2)})
    worst.sort(key=lambda w: -w["delta_deg"])

    # ---- separation of the bundled distributions against the evaluator
    out_v, ok_v, unreadable = [], [], []
    tables = {}
    for ch in st[0]:
        for res in ch:
            comp = res.name.strip().upper()
            icode = (res.seqid.icode or "").strip()
            for k in [k for k in rows
                      if k[0] == ch.name and k[1] == res.seqid.num
                      and k[2] == icode and k[4] == comp]:
                cs = RL.chis(res, k[3])
                if cs is None or any(c is None for c in cs):
                    unreadable.append(list(k))
                    continue
                try:
                    t = RL.table(comp)
                except RL.RotamerTableMissing:
                    unreadable.append(list(k))
                    continue
                tables.setdefault(comp, t.provenance()["library_name"])
                use = cs[:t.ndim]
                if len(use) != t.ndim:
                    unreadable.append(list(k))
                    continue
                v = t.percent_of_max(use)
                (out_v if rows[k]["outlier"] else ok_v).append(v)
    out_v.sort()
    ok_v.sort()
    conc = ties = 0
    for x in out_v:
        for y in ok_v:
            if x < y:
                conc += 1
            elif x == y:
                ties += 1
    npair = len(out_v) * len(ok_v)
    auc = (conc + 0.5 * ties) / npair if npair else None

    sep = {
        "outliers": len(out_v), "non_outliers": len(ok_v),
        "pairs": npair, "auc_table_ranks_outliers_lower": auc,
        "table_pct_of_max_at_outliers": {
            "min": out_v[0] if out_v else None,
            "max": out_v[-1] if out_v else None},
        "table_pct_of_max_at_non_outliers": {
            "min": ok_v[0] if ok_v else None,
            "max": ok_v[-1] if ok_v else None},
        "ranges_overlap": bool(out_v and ok_v and out_v[-1] > ok_v[0]),
        "rows_not_readable_here": unreadable,
    }
    res = {
        "model": str(model), "model_sha256_16": sha(model),
        "evaluator": "molprobity.rotalyze",
        "evaluator_version": ev.get("version"),
        "tolerance_deg": TOL_DEG,
        "residue_rows_scored": scored,
        "chi_values_compared": agree + dis,
        "chi_values_agreeing": agree,
        "chi_values_disagreeing": dis,
        "chi_values_one_side_absent": absent,
        "worst_disagreements": worst[:25],
        "separation": sep,
        "tables_consulted": tables,
        # The closing clause is selected by the measured value of
        # `ranges_overlap`, so the sentence that states the result is the
        # one this run found.
        "what_this_does_not_establish": (
            "that the bundled distributions are the library the evaluator "
            "scored against. They are a snapshot shipped with one program "
            "inside another's release, and neither the evaluator nor a "
            "validation report states which library it used. What is "
            "measured is whether a threshold on this snapshot would "
            "reproduce the evaluator's verdicts on THIS entry, which is "
            "what a proposal layer built on it would need. "
            + ("The ranges do not overlap here, so on this entry one "
               "would. The shipped decision still takes its candidates "
               "from the NCS copies of the model under examination, "
               "because one entry does not validate a threshold and a "
               "library snapshot is a dated input."
               if sep.get("ranges_overlap") is False else
               "The ranges overlap here, so on this entry no threshold "
               "would, and the shipped decision takes its candidates from "
               "the NCS copies of the model under examination.")),
    }
    pathlib.Path(a.out).write_text(json.dumps(res, indent=1, sort_keys=True))

    print(f"  {model.name}  {scored} residue row(s) scored")
    print(f"  torsion values: {agree} of {agree + dis} agree within "
          f"{TOL_DEG} deg, {dis} disagree, {absent} with one side absent")
    for w in worst[:5]:
        print(f"    {w['chain']} {w['seqid']} {w['comp']} chi{w['chi']}  "
              f"mine {w['mine']} evaluator {w['evaluator']} "
              f"delta {w['delta_deg']}")
    sp = res["separation"]
    if sp["auc_table_ranks_outliers_lower"] is not None:
        print(f"  separation: AUC {sp['auc_table_ranks_outliers_lower']:.4f} "
              f"over {sp['pairs']} pair(s)")
        print(f"    table % of max at outliers      "
              f"{sp['table_pct_of_max_at_outliers']['min']:.3f} to "
              f"{sp['table_pct_of_max_at_outliers']['max']:.3f}")
        print(f"    table % of max at non-outliers  "
              f"{sp['table_pct_of_max_at_non_outliers']['min']:.3f} to "
              f"{sp['table_pct_of_max_at_non_outliers']['max']:.3f}")
        print(f"    ranges overlap: {sp['ranges_overlap']}"
              + ("  -> no threshold on this snapshot reproduces the "
                 "evaluator" if sp["ranges_overlap"] else ""))
    print(f"\n  wrote {a.out}")
    print("  WHAT THIS DOES NOT ESTABLISH: that the snapshot is the library "
          "the evaluator scored against. Neither states which it used.")
    return 1 if dis else 0


if __name__ == "__main__":
    raise SystemExit(main())
