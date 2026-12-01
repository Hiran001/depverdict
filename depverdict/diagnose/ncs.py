# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Whether an outlier is systematic across NCS copies.

Evidence status, which `diagnose.status` records and `systematic_outliers`
returns with every result: the `systematic` and `isolated` classes are
`refuted-as-predictor`, and `poorly_determined` is `unvalidated`. On a
held-out benchmark of 96 PDB entries (2444 systematic and 1071 isolated
residue positions), with PDB-REDO's rebuilding decisions as the reference,
the two classes do not differ: 0.925 versus 0.921 left unchanged, 95% CI on
the difference [-0.015, +0.024], minimum detectable effect 0.027. Effects
larger than about 2.4 percentage points are excluded.

The distinction therefore does not predict what an expert rebuilding system
does with a residue. That is narrower than a statement about the underlying
idea: PDB-REDO leaves roughly 92% of residues unchanged in both classes, so
its decisions are a coarse reference for this question, and "PDB-REDO left
it unchanged" is not the same claim as "the geometry is real". It is the
independent reference available for the question, and it gives the
distinction no support.

Positions where the copies disagree are rebuilt more often (0.694 versus
0.925 left unchanged, intervals far apart). That comparison was not the
pre-registered hypothesis, so it is recorded as an observation that needs
its own test.

A classification from this module is a pointer to where to check the
density. It is not a reason to leave a residue unchanged or to change it.

Rationale. When a structure contains several copies of one molecule and the
same residue is an outlier in every copy, that is usually a real feature
supported by density rather than an error repeated by accident. Refinement
moves which copy crosses the threshold, so a correction applied to one copy
tends to relocate the outlier. The costly error in this setting is a
correction to geometry that is right.

Two cases from an 8-copy structure, both confirmed by density:

  a strained backbone angle is present in every copy; the copy that crosses
  the threshold changes between refinement runs, and idealising the angle
  breaks the rotamer

  a residue carries the same unusual backbone conformation in every copy, the
  copies agreeing to under a degree; a peptide flip relocates the outlier
  onto the neighbour and worsens R-free

The signal is agreement. Copies that agree closely describe the same
geometry. Copies that disagree describe a poorly determined region.
"""
from __future__ import annotations
import collections, math, statistics
import gemmi

AA3 = {"ALA","ARG","ASN","ASP","CYS","GLN","GLU","GLY","HIS","ILE","LEU","LYS",
       "MET","PHE","PRO","SER","THR","TRP","TYR","VAL","MSE"}


def _seq_of(chain) -> str:
    from ..checks.entity import AA3to1
    return "".join(AA3to1.get(r.name, "") for r in chain if r.name in AA3to1)


def ncs_groups(st: gemmi.Structure, min_identity: float = 0.95,
               min_len_ratio: float = 0.80) -> list[list[str]]:
    """Chains that are copies of one molecule, by sequence."""
    from ..checks.entity import _identity
    seqs = {ch.name: _seq_of(ch) for ch in st[0]}
    seqs = {k: v for k, v in seqs.items() if len(v) >= 20}
    groups: dict[str, list[str]] = {}
    for ch, s in sorted(seqs.items(), key=lambda kv: -len(kv[1])):
        for rep in groups:
            ratio = min(len(rep), len(s)) / max(len(rep), len(s))
            if ratio >= min_len_ratio and _identity(rep, s) >= min_identity:
                groups[rep].append(ch)
                break
        else:
            groups[s] = [ch]
    return [v for v in groups.values() if len(v) > 1]


def _phi_psi(st: gemmi.Structure) -> dict:
    """(chain, seqid) -> (phi, psi) in degrees, where both are defined."""
    out = {}
    for ch in st[0]:
        residues = [r for r in ch if r.name in AA3]
        for i, r in enumerate(residues):
            if i == 0 or i == len(residues) - 1:
                continue
            prev, nxt = residues[i - 1], residues[i + 1]
            try:
                phi, psi = gemmi.calculate_phi_psi(prev, r, nxt)
            except Exception:
                continue
            if phi is None or psi is None or phi != phi or psi != psi:
                continue
            out[(ch.name, r.seqid.num)] = (math.degrees(phi), math.degrees(psi))
    return out


def _circular_spread(angles: list[float]) -> float:
    """Standard deviation on a circle, in degrees. A plain standard deviation
    is wrong near +/-180, where 179 and -179 are two degrees apart and differ
    by 358 as numbers."""
    if len(angles) < 2:
        return 0.0
    s = sum(math.sin(math.radians(a)) for a in angles) / len(angles)
    c = sum(math.cos(math.radians(a)) for a in angles) / len(angles)
    r = math.hypot(s, c)
    if r >= 1.0:
        return 0.0
    return math.degrees(math.sqrt(-2.0 * math.log(max(r, 1e-12))))


def _is_rama_outlier(phi: float, psi: float, gly: bool) -> bool:
    """Coarse generous-region test.

    Approximate by design: this module decides whether copies agree, not
    whether a residue is formally an outlier. The formal measure is the
    Ramachandran Z from MolProbity, which a caller should prefer where it is
    available. This test drives no correction.
    """
    if gly:
        return False
    if -180 <= phi <= -20 and (-90 <= psi <= 50 or 90 <= psi <= 180 or -180 <= psi <= -150):
        return False
    if -160 <= phi <= -40 and 100 <= psi <= 180:
        return False
    if 30 <= phi <= 100 and -20 <= psi <= 90:
        return False          # left-handed helix, a populated region
    return True


def analyse(st: gemmi.Structure) -> dict:
    """Per-position consensus across NCS copies."""
    groups = ncs_groups(st)
    if not groups:
        return {"ncs_groups": 0, "note": "no NCS copies found; this analysis "
                                         "requires two or more copies of one chain",
                "positions": []}
    pp = _phi_psi(st)
    results = []
    for gi, chains in enumerate(groups):
        by_seqid = collections.defaultdict(dict)
        for ch in chains:
            for (c, num), val in pp.items():
                if c == ch:
                    by_seqid[num][ch] = val
        for num, vals in sorted(by_seqid.items()):
            if len(vals) < 2:
                continue
            phis = [v[0] for v in vals.values()]
            psis = [v[1] for v in vals.values()]
            name = ""
            for ch in st[0]:
                if ch.name == chains[0]:
                    for r in ch:
                        if r.seqid.num == num:
                            name = r.name
                            break
            gly = name == "GLY"
            n_out = sum(1 for p, s in vals.values() if _is_rama_outlier(p, s, gly))
            results.append({
                "group": gi, "chains": sorted(vals), "seqid": num, "residue": name,
                "n_copies": len(vals), "n_outlier_copies": n_out,
                "phi_spread_deg": round(_circular_spread(phis), 1),
                "psi_spread_deg": round(_circular_spread(psis), 1),
                "phi_mean": round(statistics.fmean(phis), 1),
                "psi_mean": round(statistics.fmean(psis), 1),
            })
    return {"ncs_groups": len(groups),
            "group_sizes": [len(g) for g in groups],
            "positions": results}


def systematic_outliers(st: gemmi.Structure, agreement_deg: float = 15.0,
                        min_fraction: float = 0.8) -> dict:
    """Outlier positions, classified by how the NCS copies compare.

    `systematic`: an outlier in at least `min_fraction` of the copies, with
    the phi and psi spreads both within `agreement_deg`. `poorly_determined`:
    the copies disagree. `isolated`: the copies agree and fewer than
    `min_fraction` of them are outliers. A position that is an outlier in no
    copy is omitted. The evidence status of each class is returned with the
    result.
    """
    from .status import for_key, banner
    a = analyse(st)
    systematic, isolated, disordered = [], [], []
    for p in a["positions"]:
        if p["n_outlier_copies"] == 0:
            continue
        frac = p["n_outlier_copies"] / p["n_copies"]
        agrees = max(p["phi_spread_deg"], p["psi_spread_deg"]) <= agreement_deg
        if frac >= min_fraction and agrees:
            systematic.append(p)
        elif not agrees:
            disordered.append(p)
        else:
            isolated.append(p)
    keys = ["ncs.systematic", "ncs.isolated", "ncs.poorly_determined"]
    return {
        # The evidence status is part of the payload, so that whatever
        # consumes the result receives the limitation with it.
        "evidence_status": {k: for_key(k) for k in keys},
        "evidence_banner": banner(keys),
        "ncs_groups": a["ncs_groups"], "group_sizes": a.get("group_sizes", []),
        "systematic": systematic, "isolated": isolated, "poorly_determined": disordered,
        "interpretation": {
            "systematic": "outlier in most or all copies AND copies agree closely. "
                          "Very likely real and density-supported. LEAVE ALONE; "
                          "refinement will keep moving which copy is flagged.",
            "isolated": "outlier in only some copies while copies agree. Worth "
                        "examining: may be a genuine modelling slip in one copy.",
            "poorly_determined": "copies disagree. The region is not well "
                                 "determined by the data; check B-factors and "
                                 "density before changing anything.",
        },
    }
