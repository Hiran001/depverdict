#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""At a flagged rotamer with NCS copies, what does the evidence support?

A rotamer outlier in a structure with several copies of the molecule can
be one of three things, and each calls for a different action. The copies
may disagree, with the density favouring a conformation the evaluator
accepts: there is then something to correct, and the target is measured in
the same crystal. The copies may agree, with the density supporting the
conformation the evaluator rejects: the outlier is then a feature of the
molecule, and changing it would move well-ordered model to improve a
statistic. Or the density may not separate them, and the decision is the
depositor's.

The second case is the reason the evidence is measured at each position
before an operation acts on it. `depverdict/diagnose/ncs.py` documents it from
an 8-copy structure: a strained angle present in every copy, where
idealising it broke the rotamer, and a backbone conformation on which the
copies agree to under a degree, where a flip moved the outlier onto the
neighbour and worsened R-free. That module also reports a held-out
benchmark on 96 entries that finds no difference in PDB-REDO's rebuilding
rate between systematic and isolated positions, 0.925 against 0.921, and
one component that did discriminate: positions where copies disagree, 0.694
against 0.925, registered there as an observation that has not had its own
test. This script does not test that observation. It measures the evidence
at the flagged positions of one entry.

Measured per position, over every copy the evaluator scored:

  * the torsions and their circular spread. The copies are also grouped
    into conformations, so that a bimodal set is reported as two tight
    groups and not as one broad one.
  * the evaluator's verdict and percentile.
  * the minimum 2mFo-DFc value over the side chain, per copy, as the
    measure of whether a conformation is where the data puts the atoms.

Each position is classified from those numbers by `classify`. No verdict
over the entry is computed.

Usage: ./.venv/bin/python -I bench/measure_rotamer_ncs_evidence.py \\
           MODEL.cif MAPS.mtz

Writes bench/rotamer_ncs_evidence.json unless --out names another path.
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

import gemmi                                                  # noqa: E402
from depverdict import ccp4                                     # noqa: E402
from depverdict.diagnose import density as D                     # noqa: E402
from depverdict.geometry import rotamer                         # noqa: E402
from depverdict.geometry import rotamer_lib as R                 # noqa: E402

#: Two copies are in the same conformation when every torsion agrees within
#: this many degrees. The value is the precision that the coordinates of a
#: 2.8 A model support for a torsion, and it defines the grouping below.
SAME_CONFORMER_DEG = 20.0


def sha(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def circ_spread(angles) -> float:
    a = sorted(x % 360.0 for x in angles)
    if len(a) < 2:
        return 0.0
    # The wrap-around gap is a[0] + 360 - a[-1] and is not reduced modulo
    # 360. For a set of identical angles the largest empty arc is then 360
    # and the spread 0. Reduced modulo 360 that arc would be 0, and the
    # tightest possible group would report a spread of 360.
    gaps = [a[i + 1] - a[i] for i in range(len(a) - 1)]
    gaps.append(a[0] + 360.0 - a[-1])
    return 360.0 - max(gaps)


def circ_delta(x: float, y: float) -> float:
    d = abs(x - y) % 360.0
    return min(d, 360.0 - d)


def group_conformers(rows: list, ndim: int) -> list:
    """Copies grouped into conformations, by their torsions.

    Single linkage, taken in input order: a copy joins the first group in
    which any member agrees with it within `SAME_CONFORMER_DEG` in every
    torsion, and starts a new group otherwise. A copy with a missing
    torsion is left out. A bimodal position is reported as two groups,
    each tight, because the spread of a bimodal set describes neither mode.
    """
    groups: list = []
    for r in rows:
        cs = r["chis"][:ndim]
        if any(c is None for c in cs):
            continue
        for g in groups:
            if any(all(circ_delta(cs[i], m["chis"][i]) <= SAME_CONFORMER_DEG
                       for i in range(ndim)) for m in g):
                g.append(r)
                break
        else:
            groups.append([r])
    out = []
    for g in groups:
        sig = [m.get("sidechain_min_sigma") for m in g
               if m.get("sidechain_min_sigma") is not None]
        out.append({
            "copies": sorted(m["chain"] for m in g),
            "n": len(g),
            "outliers": sum(1 for m in g if m["outlier"]),
            "chi_spread_within_group_deg": [
                round(circ_spread([m["chis"][i] for m in g
                                   if m["chis"][i] is not None]), 1)
                for i in range(ndim)],
            "evaluator_score_pct": sorted(m["score_pct"] for m in g),
            "sidechain_min_sigma": sorted(sig) or None,
            "best_sidechain_min_sigma": max(sig) if sig else None,
        })
    out.sort(key=lambda g: -g["n"])
    return out


def classify(groups: list) -> dict:
    """Which case this position is, computed from its conformation groups.

    A position with one conformation cannot be corrected toward another
    copy, because there is no other copy. Where a side-chain density value
    is missing for the accepted or for the rejected conformations, nothing
    is compared. Where the conformation the evaluator accepts is the better
    supported one, there is a target measured in this same crystal.
    Otherwise the conformation the evaluator rejects is at least as well
    supported, and moving it would not follow the density.
    """
    accepted = [g for g in groups if g["outliers"] < g["n"]]
    rejected = [g for g in groups if g["outliers"] > 0]
    if len(groups) <= 1:
        return {"case": "single_conformation",
                "why": "every scored copy is in one conformation, so this "
                       "model carries no alternative to move toward"}
    best_acc = max((g["best_sidechain_min_sigma"] for g in accepted
                    if g["best_sidechain_min_sigma"] is not None),
                   default=None)
    best_rej = max((g["best_sidechain_min_sigma"] for g in rejected
                    if g["best_sidechain_min_sigma"] is not None),
                   default=None)
    if best_acc is None or best_rej is None:
        return {"case": "density_not_read",
                "why": "a side-chain density value is missing for one of "
                       "the two conformations, so nothing is compared"}
    if best_acc > best_rej:
        return {"case": "accepted_conformation_better_supported",
                "why": f"the best-supported copy of the conformation the "
                       f"evaluator accepts reaches {best_acc} sigma against "
                       f"{best_rej} for the rejected one",
                "margin_sigma": round(best_acc - best_rej, 2)}
    return {"case": "rejected_conformation_at_least_as_well_supported",
            "why": f"the conformation the evaluator rejects reaches "
                   f"{best_rej} sigma against {best_acc} for the accepted "
                   f"one, so moving it would not follow the density",
            "margin_sigma": round(best_acc - best_rej, 2)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("maps")
    ap.add_argument("--out", default=str(HERE / "rotamer_ncs_evidence.json"))
    a = ap.parse_args(argv)

    model, maps_p = pathlib.Path(a.model), pathlib.Path(a.maps)
    for p in (model, maps_p):
        if not p.exists():
            print(f"{p} is absent. NOT A PASS: nothing was measured.")
            return 2

    r, how = ccp4.run(["molprobity.rotalyze", str(model)], timeout=3600)
    if r.returncode != 0:
        print(f"molprobity.rotalyze exited {r.returncode}. NOT A PASS: "
              f"nothing was measured, and an empty outlier list here would "
              f"be a false zero.\n{r.stderr[-400:]}")
        return 2
    ev, unkeyed = {}, []
    for line in r.stdout.splitlines():
        if line.startswith(("residue:", "SUMMARY")) or ":" not in line:
            continue
        p = line.split(":")
        h = p[0].split()
        if len(h) != 3:
            continue
        # The key comes from the shared parser, so this script and the
        # module it measures have one definition of a residue key.
        key = rotamer.residue_key(h[0], h[1], h[2])
        if key is None:
            unkeyed.append(line.strip()[:80])
            continue
        ev[key] = {"score_pct": float(p[2]), "outlier": "OUTLIER" in line}

    # The shared parser keys a residue as (chain, number, insertion code,
    # altloc, component). A flagged position is (number, insertion code,
    # component), the same triple the loop over the model builds below.
    flagged = {(k[1], k[2], k[4]) for k, v in ev.items() if v["outlier"]}
    st = gemmi.read_structure(str(model))
    st.setup_entities()
    dmaps = D.Maps(str(maps_p))

    by_pos: dict = {}
    skipped: list = []
    for ch in st[0]:
        for res in ch:
            icode = (res.seqid.icode or "").strip()
            comp = res.name.strip().upper()
            key = (res.seqid.num, icode, comp)
            if key not in flagged:
                continue
            here = [k for k in ev
                    if k[0] == ch.name and k[1] == res.seqid.num
                    and k[2] == icode and k[4] == comp]
            if not here:
                skipped.append([ch.name, res.seqid.num, comp])
                continue
            e = ev[sorted(here)[0]]
            cs = R.chis(res, sorted(here)[0][3])
            if cs is None:
                skipped.append([ch.name, res.seqid.num, key[1]])
                continue
            row = {"chain": ch.name, "chis": [
                None if c is None else round(c, 1) for c in cs],
                "score_pct": e["score_pct"], "outlier": e["outlier"]}
            try:
                s = D.sidechain_support(res, dmaps)
                conf = s["conformers"].get("") or next(
                    iter(s["conformers"].values()), {})
                vals = [x["map_2fofc_sigma"] for x in conf.get("atoms", [])]
                row["sidechain_min_sigma"] = min(vals) if vals else None
                row["unsupported_atoms"] = conf.get("unsupported_atoms")
            except Exception as exc:                        # noqa: BLE001
                row["density_error"] = f"{type(exc).__name__}: {exc}"[:90]
            by_pos.setdefault(key, []).append(row)

    positions = []
    for (seqid, icode, comp), rows in sorted(by_pos.items()):
        ndim = R.table(comp).ndim if comp in R.TABLE_FOR else len(
            rows[0]["chis"])
        groups = group_conformers(rows, ndim)
        positions.append({
            "seqid": seqid, "icode": icode, "comp": comp,
            "copies_scored": len(rows),
            "outlier_copies": sum(1 for x in rows if x["outlier"]),
            "torsions_considered": ndim,
            "chi_spread_across_all_copies_deg": [
                round(circ_spread([x["chis"][i] for x in rows
                                   if x["chis"][i] is not None]), 1)
                for i in range(ndim)],
            "conformations": groups,
            "classification": classify(groups),
            "rows": rows,
        })

    cases: dict = {}
    for p in positions:
        cases[p["classification"]["case"]] = cases.get(
            p["classification"]["case"], 0) + 1

    out = {
        "model": str(model), "model_sha256_16": sha(model),
        "maps": str(maps_p), "maps_sha256_16": sha(maps_p),
        "chains_in_model": len(st[0]),
        "ccp4_entry": how,
        "evaluator": "molprobity.rotalyze",
        "same_conformer_deg": SAME_CONFORMER_DEG,
        "flagged_positions": len(positions),
        "flagged_chain_residues": sum(p["outlier_copies"] for p in positions),
        "skipped_chain_positions": skipped,
        "cases": cases,
        "positions": positions,
        "what_this_does_not_establish": (
            "that a conformation the evaluator accepts is correct, or that "
            "one it rejects is. The minimum side-chain 2mFo-DFc value says "
            "where the data puts the atoms and is one number per copy; it is "
            "not a real-space correlation and it does not distinguish a "
            "poorly ordered side chain from a misplaced one. One entry is "
            "measured here and its flagged positions are not independent: "
            "the count of chain-residue flags exceeds the count of sequence "
            "positions because the molecule is present in several copies."),
    }
    pathlib.Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True))

    print(f"  {model.name}  {len(st[0])} chain(s), entered via {how}")
    print(f"  {out['flagged_chain_residues']} flagged chain-residue(s) over "
          f"{len(positions)} sequence position(s)\n")
    hdr = (f"  {'position':>11s} {'copies':>6s} {'flagged':>7s} "
           f"{'groups':>6s}  {'case':<48s}")
    print(hdr + "\n  " + "-" * (len(hdr) - 2))
    for p in positions:
        # The label is built first: a nested f-string that reuses the outer
        # quote needs Python 3.12, and this package supports 3.11.
        label = f"{p['seqid']} {p['comp']}"
        case = p["classification"]["case"]
        print(f"  {label:>11s} {p['copies_scored']:>6d} "
              f"{p['outlier_copies']:>7d} {len(p['conformations']):>6d}  "
              f"{case:<48s}")
    print(f"\n  cases: {json.dumps(cases)}")
    print(f"  wrote {a.out}")
    print("  WHAT THIS DOES NOT ESTABLISH: that an accepted conformation is "
          "correct. The flags are not independent across copies and one "
          "entry is measured.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
