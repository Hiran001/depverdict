#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""One rotamer round, end to end, with the evaluator judging the result.

Run in order, from a model and its map coefficients:

  1. the rotamer evaluator, to find which side-chain torsions are flagged;
  2. the decision in `depverdict/geometry/rotamer.py`, which proposes a target
     only where a strict majority of the NCS copies agree on a conformation
     the evaluator accepts, that conformation's density exceeds the flagged
     copy's, and the flagged copy is itself unsupported at the threshold
     this package uses for an atom the map does not place;
  3. the rotamer operation of `depverdict/geometry/fix.py`, which rotates onto
     the target and accepts only under the restraint, clash and density
     conditions that every operation there has to pass;
  4. the evaluator again, on the written model.

Step 4 judges the written model by the criterion the archive's pipeline
applies, and not by the acceptance conditions of step 3. The two can
differ: a restraint library whose planes stop at a monomer boundary accepts
a planarity correction that a report, whose planes span two residues, still
flags. On the entry in `bench/molprobity_agreement.json` the evaluator
reproduced a validation report's rotamer outlier set residue for residue.

Scope. The evaluator is the program the report's pipeline uses, running on
a different build. A validation report is the authority, and one is
obtained before a flag is quoted as cleared.

Usage: ./.venv/bin/python -I bench/measure_rotamer_round.py MODEL.cif MAPS.mtz

Writes bench/rotamer_round.json unless --record names another path. The
corrected model is kept only when --out-dir is given.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from depverdict.geometry import fix, rotamer                    # noqa: E402

OUT = HERE / "rotamer_round.json"


def sha(p) -> str:
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()[:16]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("maps")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--record", default=str(OUT))
    a = ap.parse_args(argv)

    model, maps_p = pathlib.Path(a.model), pathlib.Path(a.maps)
    for p in (model, maps_p):
        if not p.exists():
            print(f"{p} is absent. NOT A PASS: nothing was measured.")
            return 2

    try:
        prop = rotamer.propose(str(model), str(maps_p))
    except rotamer.EvaluatorFailed as e:
        print(f"{e}\nNOT A PASS: nothing was measured.")
        return 2

    # The denominator is checked before anything is applied. Every flag the
    # evaluator raised has to carry a case, or the case counts below would
    # describe a subset of the flags.
    if not prop["accounting_covers_every_considered_flag"]:
        print(f"the accounting holds {prop['accounting_entries']} entry(ies) "
              f"for {prop['considered_chain_residues']} flagged "
              f"chain-residue(s), so a position was dropped. NOT A PASS.")
        return 2

    tmp = None
    out_dir = a.out_dir
    if not out_dir:
        tmp = tempfile.TemporaryDirectory(prefix="rotaround_")
        out_dir = tmp.name

    rec = {
        "model": str(model), "model_sha256_16": sha(model),
        "maps": str(maps_p), "maps_sha256_16": sha(maps_p),
        "evaluator": prop["evaluator"], "ccp4_entry": prop["ccp4_entry"],
        "weak_sigma": prop["weak_sigma"],
        "same_conformer_deg": prop["same_conformer_deg"],
        "chains_in_model": prop["chains_in_model"],
        "flags_considered": prop["considered_chain_residues"],
        "accounting_entries": prop["accounting_entries"],
        "accounting_covers_every_considered_flag":
            prop["accounting_covers_every_considered_flag"],
        "decision_cases": prop["cases"],
        "accounting": prop["accounting"],
        "operations_proposed": prop["operations"],
    }

    if not prop["operations"]:
        # An empty proposal is a result, recorded with the state
        # `nothing_proposed`: nothing was corrected and nothing was shown to
        # be correctable. The per-flag cases give the reason for each.
        rec.update(state="nothing_proposed",
                   why="no flagged position met all three conditions; the "
                       "per-flag cases above say which condition each "
                       "failed. No model was written and no flag cleared.")
        pathlib.Path(a.record).write_text(json.dumps(rec, indent=1,
                                                     sort_keys=True))
        print(f"  {prop['considered_chain_residues']} flag(s) considered, "
              f"0 proposed")
        print(f"  cases: {json.dumps(prop['cases'])}")
        print(f"  NOTHING WAS CORRECTED. This is not a pass: the decision "
              f"abstained on every flag and the reasons are in "
              f"{a.record}.")
        return 0

    # The acceptance is given the same map the proposal was made against,
    # as in bench/run_rotamer_case_series.py: every operation is measured
    # against the density at its new coordinates, and a different map would
    # judge a proposal by evidence it was not made from.
    res = fix.apply(str(model), prop["operations"], out_dir,
                    "rotamer_round.cif", sf=str(maps_p))
    after = rotamer.evaluate(res["output"])["rows"]
    before = rotamer.evaluate(str(model))["rows"]
    ob = {k for k, v in before.items() if v["outlier"]}
    oa = {k for k, v in after.items() if v["outlier"]}
    # Each target is keyed as the evaluator keys a residue, with five
    # fields: chain, number, insertion code, altloc and component. The set
    # can then be compared with `ob` and `oa` and used to index `before`
    # and `after`. The key is built from the accounting entry that produced
    # each operation, so the component and the insertion code come from the
    # same row rather than from a lookup by number that two residues could
    # satisfy. The loop variable is `row`, because `a` holds the parsed
    # arguments in this function.
    targeted = set()
    for row in prop["accounting"]:
        if row["case"] != "proposed":
            continue
        targeted.add((str(row["chain"]), int(row["seqid"]),
                      (row.get("icode", "") or "").strip(),
                      (row.get("altloc", "") or "").strip().upper(),
                      str(row["comp"]).strip().upper()))
    # A target is judged only if it was an outlier before and was scored
    # after. One the evaluator did not score is listed apart and is not a
    # cleared flag.
    judged = {k for k in targeted if k in ob and k in after}
    unjudged = sorted(list(x) for x in (targeted - judged))

    rec.update({
        "output": res["output"], "output_sha256_16": sha(res["output"]),
        "operations_applied": res["operations_applied"],
        "operations_declined": res["operations_declined"],
        "atoms_moved": res["atoms_moved"],
        "restraints_evaluated": res["restraints_evaluated"],
        "library_outliers_before": res["outliers_before"],
        "library_outliers_after": res["outliers_after"],
        "inputs_unchanged": res["inputs_unchanged"],
        "evaluator_outliers_before": len(ob),
        "evaluator_outliers_after": len(oa),
        "targeted": sorted(list(x) for x in targeted),
        "targeted_judged": sorted(list(x) for x in judged),
        "targets_not_scored_before_or_after": unjudged,
        "targeted_cleared": sorted(list(x) for x in (judged - oa)),
        "targeted_remaining": sorted(list(x) for x in (judged & oa)),
        "new_outliers": sorted(list(x) for x in (oa - ob)),
        "per_target": [
            {"key": list(k),
             "chain": k[0], "seqid": k[1], "icode": k[2], "altloc": k[3],
             "comp": k[4],
             "score_pct_before": before[k]["score_pct"],
             "score_pct_after": after[k]["score_pct"],
             "rotamer_before": before[k]["rotamer"] or "OUTLIER",
             "rotamer_after": after[k]["rotamer"] or "OUTLIER",
             "cleared": k not in oa}
            for k in sorted(judged)],
        "state": "applied",
        "what_this_does_not_establish": (
            "that a validation report will agree. This is the same program "
            "the archive's pipeline uses, on a different build, and the "
            "report is the authority. It also says nothing about the fit to "
            "the data: a torsion rotation changes no bond length and no "
            "bond angle, and whether the model explains the density better "
            "requires a re-refinement and a new report. One entry is "
            "measured, and its flags are not independent because the "
            "molecule is present in several copies."),
    })
    pathlib.Path(a.record).write_text(json.dumps(rec, indent=1,
                                                 sort_keys=True))

    print(f"  {model.name}  {prop['chains_in_model']} chain(s)")
    print(f"  {prop['considered_chain_residues']} flag(s) considered  ->  "
          f"cases {json.dumps(prop['cases'])}")
    print(f"  {len(res['operations_applied'])} applied, "
          f"{len(res['operations_declined'])} declined, "
          f"{res['atoms_moved']} atom(s) moved")
    lib_b = res["outliers_before"]
    lib_a = res["outliers_after"]
    print(f"  restraint library: {lib_b} -> {lib_a} over "
          f"{res['restraints_evaluated']} restraint(s)")
    print(f"\n  evaluator, on the written model:")
    print(f"    outliers        {len(ob)} -> {len(oa)}")
    print(f"    targeted        {len(targeted)}")
    print(f"    cleared         {len(targeted - oa)} of {len(targeted)}")
    print(f"    still flagged   {sorted(targeted & oa)}")
    print(f"    NEW outliers    {sorted(oa - ob)}")
    for t in rec["per_target"]:
        print(f"      {t['chain']} {t['seqid']:4d}{t['icode'] or ' '} "
              f"{t['comp']}  "
              f"{t['score_pct_before']:6.2f}% -> {t['score_pct_after']:6.2f}%"
              f"   {t['rotamer_before']:>8s} -> {t['rotamer_after']:>8s}")
    print(f"\n  wrote {a.record}")
    print("  WHAT THIS DOES NOT ESTABLISH: that a validation report will "
          "agree, or that the fit to the data improved. A report is the "
          "authority and a re-refinement is a separate question.")
    if tmp is not None:
        print(f"  NOTE: the corrected model was written into a temporary "
              f"directory and is gone. Pass --out-dir to keep it.")
        tmp.cleanup()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
