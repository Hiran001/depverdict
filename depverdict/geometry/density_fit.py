#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Fit a side chain to the density, rather than to a rotamer library's mode.

A correction made toward a library ideal can clear the flag it targets
and then be reversed by refinement, where the density at the site does
not agree with the library. The condition that admits such a correction
asks whether every moved atom remains in ordered density and whether its
support falls by more than a threshold. **That is a weaker question than
whether the atom moved toward the density**, and a refinement answers the
second. An operation that is to survive a refinement is therefore scored
on the map, not on a library.

What it does, which is what a person does in Coot:

  * reads the rotamer library's modes for the component, which are the
    conformations that occur, so the search is over real conformations
    rather than an arbitrary grid;
  * applies each in memory with the existing torsion operation, so the
    geometry of the result is whatever that operation guarantees;
  * scores each by the weakest side-chain atom's 2mFo-DFc value, because
    a conformation is only as well placed as its worst atom;
  * keeps the best, and proposes it only if it beats the conformation the
    model already has by a stated margin and introduces no clash.

The clash condition has two parts. Contacts inside the moved residue are
counted, with pairs closer than `fix.WITHIN_RESIDUE_MIN_BONDS` bonds
excluded because no torsion changes them. `fix._overlaps` excludes a
residue's whole interior by default, which suits a bond or angle
correction and not this operation, since rotating a torsion is the one
act that swings a side-chain atom onto its own backbone. The comparison
is per pair, through `fix.clash_verdict`. A maximum compared with a
maximum would accept a conformation that relieves one deep contact and
creates a different, shallower one.

Scope. This is not a real-space refinement: nothing is minimised and no
atom moves off a library mode. It chooses among the conformations the
library lists and reports the map's value for each. The continuous
search between modes is `real_space`.

The difference map is not used. Candidates are scored on 2mFo-DFc alone.
`DELFWT/PHDELWT` shows where density is unexplained, which is where a
conformation better than any mode might lie, and moving an atom on it
would be the continuous fit this operation does not do.
"""
from __future__ import annotations

import gemmi

from . import fix as _fix
from . import rotamer_lib
from ..diagnose import density as D

#: How many of the library's modes to try. The table is ordered by
#: torsion density, so the tail is conformations that barely occur.
TOP_MODES = 24

#: The improvement in the weakest side-chain sigma a new conformation
#: must show before it is taken. Below this the two conformations are
#: not distinguishable by this measurement and the model's own is kept,
#: because a move on a difference the map cannot resolve is not a
#: correction.
MIN_GAIN_SIGMA = 0.30

#: A contact closer than this is a clash, matching the geometry route's
#: own bar so the two operations cannot disagree about what a clash is.
CLASH = _fix.CLASH


def _weakest(res, maps, altloc: str = ""):
    """The weakest side-chain 2mFo-DFc sigma of one conformer and its
    atom, or (None, None).

    None is a missing measurement and never a score. A conformation whose
    density could not be read is declined rather than ranked last, since
    ranking it would let an unreadable conformation win by default when
    every readable one is weak.
    """
    s = D.sidechain_support(res, maps)
    confs = s["conformers"]
    key = (altloc or "").strip().upper()
    conf = confs.get(key)
    if conf is None and not key and len(confs) == 1:
        conf = next(iter(confs.values()))
    if conf is None:
        return None, None
    vals = [(a.get("map_2fofc_sigma"), a.get("atom"))
            for a in conf.get("atoms", [])
            if a.get("map_2fofc_sigma") is not None]
    if not vals:
        return None, None
    v, name = min(vals, key=lambda t: t[0])
    return v, name


def _snapshot(res):
    return [gemmi.Position(a.pos.x, a.pos.y, a.pos.z) for a in res]


def _restore(res, snap):
    for a, p in zip(res, snap):
        a.pos = gemmi.Position(p.x, p.y, p.z)


def fit_residue(st, res, rt, maps, *, chain_name: str, seqid: int,
                altloc: str = "", top: int = TOP_MODES,
                min_gain: float = MIN_GAIN_SIGMA) -> dict:
    """The best-scoring library mode for this side chain, or a decline.

    A decline made on the map or on contacts carries the figures that
    caused it, so a caller can review it from the record without
    rerunning. The structure is left in its input conformation: every
    candidate is restored after it is scored, and the chosen torsions
    are returned in `chis` for the caller to apply.
    """
    comp = res.name.strip().upper()
    try:
        tab = rotamer_lib.table(comp)
    except Exception as exc:                                # noqa: BLE001
        return {"declined": f"no rotamer table for {comp}: "
                            f"{type(exc).__name__}", "comp": comp}
    n = rotamer_lib.n_chi(comp)
    if not n:
        return {"declined": f"{comp} has no side-chain torsion, so there "
                            f"is nothing to fit", "comp": comp}

    now = rotamer_lib.chis(res, altloc)
    if now is None or any(x is None for x in now[:n]):
        return {"declined": f"{comp} does not carry every atom its "
                            f"torsions need, so its current conformation "
                            f"cannot be measured", "comp": comp}

    base, base_atom = _weakest(res, maps, altloc)
    if base is None:
        return {"declined": "the density of the conformation the model "
                            "holds could not be read, so there is nothing "
                            "to improve on", "comp": comp}

    modes = tab.modes(top=top)
    if not modes:
        return {"declined": f"the rotamer table for {comp} lists no mode, "
                            f"so there is no candidate to try",
                "comp": comp}

    snap = _snapshot(res)
    # No pre-built neighbour search is passed below. Each candidate
    # moves atoms, and a search built before they moved would index them
    # at their old positions and report bonded pairs as clashing.
    # `_overlaps` builds its own when given none, which is slower and
    # correct.
    #
    # Contacts inside the residue are counted, for the reason the module
    # docstring gives: rotating a torsion can swing a side-chain atom
    # onto its own backbone, and `fix._overlaps` excludes the residue's
    # interior unless asked to include it.
    sep = _fix.bond_separations(rt)

    def overlaps_now():
        return _fix._overlaps(st, list(res), res, ns=None,
                              chain_name=chain_name,
                              within_residue=True, bond_separation=sep)

    before_overlap = overlaps_now()
    worst_before = max(before_overlap.values(), default=0.0)

    tried, best = [], None
    for mode in modes:
        # `modes()` returns a record per peak,
        # {"chis": [...], "value": ..., "percent_of_max": ...}, so the
        # torsions are taken from its `chis` field.
        target = list(mode["chis"])[:n]
        if len(target) < n:
            continue
        r = _fix.op_rotamer(st, res, rt,
                            {"chain": chain_name, "seqid": seqid,
                             "altloc": altloc, "chis": target})
        if "applied" not in r:
            tried.append({"chis": [round(x, 1) for x in target],
                          "percent_of_max": mode.get("percent_of_max"),
                          "declined": str(r.get("declined"))[:90]})
            _restore(res, snap)
            continue
        sig, atom = _weakest(res, maps, altloc)
        after_overlap = overlaps_now()
        worst_after = max(after_overlap.values(), default=0.0)
        # Compared pair by pair, not maximum against maximum. A test on
        # the worst overlap alone would accept a conformation that
        # relieves one deep contact and creates a different, shallower
        # one, because the maximum falls. `fix.clash_verdict` makes the
        # comparison and is shared with the other torsion operations.
        verdict = _fix.clash_verdict(before_overlap, after_overlap)
        row = {"chis": [round(x, 1) for x in target],
               "percent_of_max": mode.get("percent_of_max"),
               "weakest_sigma": None if sig is None else round(sig, 3),
               "weakest_atom": atom,
               "worst_overlap": round(worst_after, 3),
               "clash_pairs_worsened": verdict["clash_pairs"],
               "clashes": bool(verdict["worsened"])}
        tried.append(row)
        if sig is not None and not row["clashes"]:
            if best is None or sig > best["weakest_sigma"]:
                best = row
        _restore(res, snap)

    rec = {"comp": comp, "chain": chain_name, "seqid": seqid,
           "altloc": altloc, "n_chi": n,
           "modes_tried": len(tried),
           "current_chis": [round(x, 1) for x in now[:n]],
           "current_weakest_sigma": round(base, 3),
           "current_weakest_atom": base_atom,
           "worst_overlap_before": round(worst_before, 3),
           "contacts_measured_before": len(before_overlap),
           "within_residue_contacts_reported": True,
           "within_residue_min_bonds": _fix.WITHIN_RESIDUE_MIN_BONDS,
           "clash_comparison": "per contact pair, via fix.clash_verdict",
           "candidates": tried,
           "rotamer_table": tab.provenance()}

    if best is None:
        rec["declined"] = (
            f"no library mode could be applied and scored: "
            f"{len(tried)} tried, every one declined by the torsion "
            f"operation, unreadable in the map, or clashing")
        return rec
    gain = best["weakest_sigma"] - base
    rec["best"] = best
    rec["gain_sigma"] = round(gain, 3)
    if gain < min_gain:
        rec["declined"] = (
            f"the best library mode puts the weakest side-chain atom at "
            f"{best['weakest_sigma']:.3f} sigma against "
            f"{base:.3f} for the conformation the model holds, a gain of "
            f"{gain:+.3f}, under the {min_gain} this requires. The two "
            f"are not distinguishable by this map and the model's own "
            f"conformation is kept.")
        return rec
    rec["applied"] = True
    rec["chis"] = best["chis"]
    rec["because"] = (
        f"the weakest side-chain atom rises from {base:.3f} to "
        f"{best['weakest_sigma']:.3f} sigma, a gain of {gain:+.3f}, on a "
        f"conformation the rotamer library lists, with no contact pair "
        f"created or deepened past {CLASH} A, counting the contacts "
        f"inside the residue itself")
    return rec
