#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The mechanism test for the rotamer operation: does a restrained
refinement reach the corrected torsions on its own?

The mechanism, stated before the measurement: a rotamer change is a
discrete jump across a torsional barrier, so a restrained refinement
started from the uncorrected model cannot make it. The reference case is
the bond and angle corrections this package applies, which a restrained
refinement subsumes: two arms differing only in whether the correction was
applied gave identical geometry classes.

The test reads torsions and not flag counts. A criterion on flags would be
met by the refinement improving the flags for any reason, and the
mechanism is a claim about reachability. Both arms are therefore refined
under the identical protocol and the torsions of the corrected residues
are compared.

The predicted direction: the two arms diverge at the corrected residues,
where the bond and angle arms converged. If the uncorrected arm arrives at
the corrected torsions by itself, the mechanism is refuted, whatever the
flag counts do.

Usage: ./.venv/bin/python -I bench/measure_rotamer_survives_refinement.py \\
           --sf DATA.mtz [--round ROUND.json] [--record OUT.json]

Reads the round record written by bench/measure_rotamer_round.py and
writes bench/rotamer_survives_refinement.json.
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

import gemmi                                                  # noqa: E402
from depverdict.geometry import rotamer_lib                      # noqa: E402
from depverdict.refine import refmac                             # noqa: E402

OUT = HERE / "rotamer_survives_refinement.json"

#: The number of refinement cycles, identical for both arms. Each arm is
#: run through `refmac.run` with its default keywords and no TLS group
#: file. A deposited model states total displacement parameters while the
#: program writes residual ones, so supplying the model with its own TLS
#: groups would count that contribution twice.
NCYC = 10

#: Two torsions are the same within this many degrees. It is wider than
#: the 1 degree to which the chi definitions agree with the evaluator,
#: because a refinement moves a torsion by a few degrees for ordinary
#: reasons and the question here is whether it crossed a barrier.
SAME_DEG = 30.0


def sha(p) -> str:
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()[:16]


def tag(key) -> str:
    """A JSON-safe key. A tuple cannot be a JSON object key, so the torsion
    tables are keyed by this string from the start and the record can be
    written as it stands once both refinements have run."""
    return "/".join(str(x) for x in key)


def model_key(chain, res, altloc: str = "") -> tuple:
    """The target key, defined once for both sides of the comparison.

    Five fields: chain, number, insertion code, alternate conformation and
    component, the shape of a target in the round record. A recorded target
    and a residue of a model are comparable only under one key shape; under
    two, nothing would match and every torsion list would be empty.
    """
    return (chain.name, res.seqid.num, (res.seqid.icode or "").strip(),
            altloc, res.name.strip().upper())


def normalise(t) -> tuple:
    """A recorded target, padded to the five-field key.

    A round record whose targets carry three fields (chain, number,
    component) or four (with the insertion code) is read with the missing
    fields empty, so that it still matches the residues of the model.
    """
    t = list(t)
    if len(t) == 3:          # chain, number, component
        return (str(t[0]), int(t[1]), "", "", str(t[2]).upper())
    if len(t) == 4:          # chain, number, insertion code, component
        return (str(t[0]), int(t[1]), str(t[2]), "", str(t[3]).upper())
    return (str(t[0]), int(t[1]), str(t[2]), str(t[3]), str(t[4]).upper())


def chis_at(model: str, targets: list) -> dict:
    """The torsions of each target, keyed as the targets are.

    Every target has to be found. A target that matches no residue would
    leave its comparison empty, and an empty comparison would be counted
    as divergence, so the run stops with SystemExit rather than score it.
    """
    want = {normalise(t) for t in targets}
    st = gemmi.read_structure(str(model))
    st.setup_entities()
    out = {}
    for ch in st[0]:
        for res in ch:
            for al in {"", *{a.altloc for a in res if a.altloc}}:
                k = model_key(ch, res, al)
                if k not in want:
                    continue
                cs = rotamer_lib.chis(res, al)
                out[tag(k)] = [None if c is None else round(c, 2)
                               for c in (cs or [])]
    missing = sorted(tag(k) for k in want if tag(k) not in out)
    if missing:
        raise SystemExit(
            f"{len(missing)} of {len(want)} target(s) match no residue in "
            f"{model}: {missing}. NOTHING WAS MEASURED. An empty torsion "
            f"comparison would be scored as the arms diverging, which is "
            f"evidence for the mechanism, so the run stops instead.")
    return out


def circ(a: float, b: float) -> float:
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", default=str(HERE / "rotamer_round.json"))
    ap.add_argument("--sf", required=True)
    ap.add_argument("--record", default=str(OUT))
    a = ap.parse_args(argv)

    rp = pathlib.Path(a.round)
    if not rp.exists():
        print(f"{rp} is absent. NOT A PASS: nothing was measured. Run "
              f"bench/measure_rotamer_round.py first.")
        return 2
    rnd = json.loads(rp.read_text())
    if rnd.get("state") != "applied":
        print(f"the round record says state={rnd.get('state')!r}, so there "
              f"is no corrected model to compare. NOT A PASS.")
        return 2
    uncorrected = pathlib.Path(rnd["model"])
    corrected = pathlib.Path(rnd["output"])
    for p in (uncorrected, corrected, pathlib.Path(a.sf)):
        if not p.exists():
            print(f"{p} is absent. NOT A PASS: nothing was measured.")
            return 2
    if sha(uncorrected) != rnd["model_sha256_16"]:
        print(f"{uncorrected} has changed since the round was recorded "
              f"({sha(uncorrected)} against {rnd['model_sha256_16']}). "
              f"NOT A PASS: the arms would not differ only in the "
              f"correction.")
        return 2

    targets = [tuple(x) for x in rnd["targeted"]]
    try:
        refmac.find_refmac()
    except refmac.RefmacNotFound as e:
        print(f"{e}\nNOT A PASS: nothing was measured.")
        return 2

    arms = {}
    with tempfile.TemporaryDirectory(prefix="rotarefine_") as t:
        d = pathlib.Path(t)
        for name, src in (("uncorrected", uncorrected),
                          ("corrected", corrected)):
            r = refmac.run(str(src), a.sf, str(d / name), ncyc=NCYC)
            arms[name] = {
                "input": str(src), "input_sha256_16": sha(src),
                "r_initial": r.get("r_initial"),
                "r_final": r.get("r_final"),
                "rfree_initial": r.get("rfree_initial"),
                "rfree_final": r.get("rfree_final"),
                "chis_before": chis_at(str(src), targets),
                "chis_after": chis_at(r["xyzout"], targets),
            }

    rows = []
    for key in targets:
        k = tuple(key)
        unc = arms["uncorrected"]["chis_after"].get(tag(normalise(k)), [])
        cor = arms["corrected"]["chis_after"].get(tag(normalise(k)), [])
        start = arms["uncorrected"]["chis_before"].get(tag(normalise(k)), [])
        tgt = arms["corrected"]["chis_before"].get(tag(normalise(k)), [])
        n = min(len(unc), len(cor))
        deltas = [round(circ(unc[i], cor[i]), 1) for i in range(n)
                  if unc[i] is not None and cor[i] is not None]
        # Did the uncorrected arm reach the corrected torsions by itself?
        # An empty comparison is not an answer: read as "did not reach", it
        # would count as the arms diverging, the outcome that supports the
        # mechanism. An empty list therefore stops the run.
        if not deltas:
            raise SystemExit(
                f"no torsion could be compared for {k}, so this target "
                f"establishes nothing. NOTHING WAS MEASURED: an empty "
                f"comparison scored as divergence would read as support "
                f"for the mechanism.")
        reached = max(deltas) <= SAME_DEG
        rows.append({
            "key": list(k),
            "uncorrected_start": start, "correction_target": tgt,
            "uncorrected_after_refinement": unc,
            "corrected_after_refinement": cor,
            "per_torsion_divergence_deg": deltas,
            "max_divergence_deg": max(deltas) if deltas else None,
            "uncorrected_arm_reached_the_corrected_torsions": reached,
        })

    converged = [r for r in rows
                 if r["uncorrected_arm_reached_the_corrected_torsions"]]
    diverged = [r for r in rows
                if not r["uncorrected_arm_reached_the_corrected_torsions"]]
    # The verdict is computed from the per-target rows: refuted, supported
    # or mixed.
    if converged and not diverged:
        verdict = ("REFUTED: the restrained refinement reached the corrected "
                   "torsions from the uncorrected model at every target, so "
                   "the correction is subsumed by the refinement exactly as "
                   "the bond and angle corrections were")
    elif diverged and not converged:
        verdict = ("SUPPORTED at every target: the restrained refinement did "
                   "not reach the corrected torsions from the uncorrected "
                   "model, so the two arms diverge where the bond and angle "
                   "arms converged")
    else:
        verdict = (f"MIXED: the refinement reached the corrected torsions at "
                   f"{len(converged)} of {len(rows)} target(s) and not at "
                   f"{len(diverged)}, so the mechanism holds for some "
                   f"targets and not others and the per-target rows are the "
                   f"result rather than any summary of them")

    rec = {"protocol_ncyc": NCYC, "same_torsion_deg": SAME_DEG,
           "round_record": str(rp), "targets": [list(x) for x in targets],
           "arms": arms, "per_target": rows,
           "n_targets": len(rows),
           "n_uncorrected_arm_converged": len(converged),
           "n_diverged": len(diverged),
           "verdict": verdict,
           "what_this_does_not_establish": (
               "that the corrected torsions are correct. It establishes "
               "whether a restrained refinement can reach them from the "
               "uncorrected model, which is the registered mechanism and "
               "nothing more. R and R-free are reported for both arms and "
               "are not a verdict: the arms differ in three side chains of "
               "a model with thousands of atoms and no difference between "
               "them at that scale would be interpretable."),
           }
    pathlib.Path(a.record).write_text(json.dumps(rec, indent=1,
                                                 sort_keys=True))

    for name in ("uncorrected", "corrected"):
        m = arms[name]
        print(f"  {name:12s} R {m['r_initial']} -> {m['r_final']}   "
              f"R-free {m['rfree_initial']} -> {m['rfree_final']}")
    print()
    for r in rows:
        print(f"  {r['key'][0]} {r['key'][1]:4d} {r['key'][2]}")
        print(f"    start      {r['uncorrected_start']}")
        print(f"    target     {r['correction_target']}")
        print(f"    uncorr ref {r['uncorrected_after_refinement']}")
        print(f"    corr   ref {r['corrected_after_refinement']}")
        print(f"    divergence {r['per_torsion_divergence_deg']} deg   "
              f"refinement reached the target: "
              f"{r['uncorrected_arm_reached_the_corrected_torsions']}")
    print(f"\n  {verdict}")
    print(f"  wrote {a.record}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
