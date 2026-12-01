# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""What the map says about the atoms a flag names, and about additions.

Two capabilities, both answering questions that `density.assess` cannot
because it is per residue:

1. `decide_flag` takes one validation flag and returns the state the
   evidence supports for that flag's atoms. A flag is not a defect: it is
   a statement that a value sits outside a reference distribution, and
   whether the model is wrong is a separate question with a separate
   answer.

2. `assess_additions` measures every non-polymer component against the
   map. A component placed where there is no density is usually not
   flagged in a validation report, so triage of report flags does not
   reach a spurious glycerol, an extra phosphate or a sulfate.
   `refine.waters.triage` covers waters and only waters; this covers
   every other non-polymer component.

The four states of a flag

- `actionable`      the map contradicts the model at these atoms
- `accurate`        the flag is right and the model is not wrong: the data
                    is weak here, and rebuilding would model order that
                    was not observed
- `unsupported`     the flag is real and this data cannot say what should
                    move, so any change is cosmetic
- `not_assessed`    no instrument applied to these atoms

`not_assessed` is never a pass.

Thresholds come from `density` rather than being restated here: `WEAK`,
`ORDERED`, and the `mean_b > 2 * model_mean_b` rule that `density.assess`
applies, so that one concept has one threshold.

On an empty input: a flag that names no atom is `not_assessed`. A model
in which no component is measured gives the verdict `nothing_to_assess`
with an empty component list, and its waters and components with no
heavy atom are counted in `n_not_assessed`. With no map, every flag that
names an atom and the component assessment are `not_assessed`, with the
absence of a map as the reason.
"""
from __future__ import annotations

import gemmi

from .density import ORDERED, WEAK, Maps, model_mean_b as _model_mean_b

#: Multiple of the model's mean B above which a group is read as
#: disordered. The value `density.assess` already uses for `b_flag`.
DISORDER_B_MULTIPLE = 2.0

#: mFo-DFc at or below this, in sigma, is the map actively rejecting an
#: atom rather than merely not supporting it. Chosen as the level at which
#: a difference peak would be modelled rather than ignored.
REJECTED_FOFC = -3.0

#: What the verdict of `assess_additions` reads: `WEAK`, imported from
#: `diagnose.density` above, and the fraction of a component's heavy atoms
#: below it. All of them below is `unsupported`, any of them
#: `partially_unsupported`, none `supported`. `ORDERED` selects the atoms
#: listed in `atoms_below_ordered` and does not enter the state. No
#: real-space correlation enters the verdict, and `_rscc` below is not
#: called by it.

#: Components that are solvent or a crystallisation agent rather than the
#: subject of the structure. The set labels a row (`is_solventish`) and
#: admits a residue of one of these names that is not marked as a
#: heteroatom record. It does not enter the state, which is decided on
#: the measurement.
_SOLVENTISH = {"HOH", "DOD", "WAT", "GOL", "EDO", "PEG", "PG4", "SO4",
               "PO4", "ACT", "CL", "NA", "MG", "CA", "ZN", "K", "IOD",
               "BR", "DMS", "MPD", "TRS", "EPE", "FLC", "CIT"}


class NoMap(RuntimeError):
    """A decision was requested and no map was given.

    The functions in this module do not raise it: with no map they return
    `not_assessed`.
    """


def _atom_index(st: gemmi.Structure, model_index: int = 0) -> dict:
    """Every atom, keyed by chain, residue number and atom name.

    A key built from names rather than from position is unaffected by a
    change of atom order, which any rewrite of a model can make.
    """
    out = {}
    for ch in st[model_index]:
        for r in ch:
            for a in r:
                out[(ch.name, r.seqid.num, a.name)] = (r, a)
    return out


def _measure(atoms, maps: Maps) -> list:
    """Per-atom density and B, carrying the raw value beside the rounded one.

    The rounded fields are what a reader sees. `decide_flag` makes every
    comparison on the `_raw` fields, so that a decision close to a
    threshold is made by the data and not by rounding to two decimals.
    `assess_additions` classifies on the rounded `map_2fofc_sigma`.
    """
    rows = []
    for (res, a) in atoms:
        b, d = maps.at(a.pos)
        rows.append({"atom": a.name, "resname": res.name,
                     "seqid": res.seqid.num,
                     "b_iso": round(a.b_iso, 1), "occ": round(a.occ, 2),
                     "map_2fofc_sigma": round(b, 2),
                     "map_fofc_sigma": round(d, 2) if d is not None else None,
                     "b_iso_raw": a.b_iso,
                     "map_2fofc_sigma_raw": b,
                     "map_fofc_sigma_raw": d})
    return rows


def decide_flag(flag: dict, st: gemmi.Structure, maps: Maps | None,
                mean_b: float | None = None, model_index: int = 0) -> dict:
    """The state the evidence supports for one flag's own atoms.

    `flag` names its atoms as a list of `(chain, seqid, atom)`. An atom
    the model does not carry is reported in the result, in
    `atoms_not_in_model` or in the `reason`: a riding hydrogen that the
    validator adds itself is an atom absent from this model, not a failed
    measurement.
    """
    named = flag.get("atoms_at") or ()
    if not named:
        return {**flag, "state": "not_assessed",
                "reason": "the flag names no atom, so nothing could be "
                          "measured for it",
                "evidence": []}

    if maps is None:
        return {**flag, "state": "not_assessed",
                "reason": "no map was supplied, so no density evidence "
                          "exists for these atoms. This is not a pass",
                "evidence": []}

    index = _atom_index(st, model_index)
    found, missing = [], []
    for key in named:
        hit = index.get(tuple(key))
        if hit is None:
            missing.append(key)
        else:
            found.append(hit)

    # A contact needs both atoms. Deciding a two-atom contact from the one
    # atom present would measure whether that atom is in density, which is
    # a different question. The riding hydrogens the validator adds are the
    # common case: the contact is real and is not measurable from these
    # coordinates.
    if missing and flag.get("kind") in ("clash", "contact", "symm-clash"):
        hydrogens = all(str(k[2]).upper().startswith("H") for k in missing)
        return {**flag, "state": "not_assessed",
                "reason": ("this contact names "
                           + ("a hydrogen the model does not carry; the "
                              "validator adds them itself, so the contact "
                              "is real and cannot be measured from these "
                              "coordinates"
                              if hydrogens else
                              f"atom(s) absent from the model: {missing}")
                           + ". A contact cannot be decided from the one "
                             "atom that is present"),
                "atoms_not_in_model": missing,
                "evidence": _measure(found, maps) if found else []}

    if missing and not found:
        hydrogens = all(str(k[2]).upper().startswith("H") for k in missing)
        return {**flag, "state": "not_assessed",
                "reason": ("every atom this flag names is a hydrogen the "
                           "model does not carry; the validator adds them "
                           "itself, so the contact is real and cannot be "
                           "measured from these coordinates"
                           if hydrogens else
                           f"none of the atoms this flag names is in the "
                           f"model: {missing}"),
                "evidence": []}

    rows = _measure(found, maps)
    if mean_b is None:
        mean_b = _model_mean_b(st)

    worst_2fofc_raw = min(r["map_2fofc_sigma_raw"] for r in rows)
    worst_2fofc = round(worst_2fofc_raw, 2)
    diffs = [r["map_fofc_sigma_raw"] for r in rows
             if r["map_fofc_sigma_raw"] is not None]
    worst_fofc_raw = min(diffs) if diffs else None
    worst_fofc = (round(worst_fofc_raw, 2)
                  if worst_fofc_raw is not None else None)
    group_b = sum(r["b_iso_raw"] for r in rows) / len(rows)
    # The disorder threshold applies to the B of the weakest atom, not to
    # the group mean. A bound on a mean is not a bound on its members: a
    # weak atom at B 95 averaged with an ordered one at B 50 gives 72,
    # which can fall under the threshold while the weak atom is over it.
    # The question is whether the atom the map does not hold is
    # disordered, so that atom's own B is compared.
    weakest = min(rows, key=lambda r: r["map_2fofc_sigma_raw"])
    weakest_b = weakest["b_iso_raw"]
    disordered = (mean_b is not None
                  and weakest_b > DISORDER_B_MULTIPLE * mean_b)

    # A separation below the resolution cannot be judged by this map. Two
    # atoms closer than the resolution of the data merge into one density
    # feature, so the map is satisfied by them being close and cannot say
    # they should be apart. The branch applies to a non-bonded contact
    # only: every covalent bond is shorter than the resolution of any
    # ordinary data set, so a bond flag would be unresolvable by
    # construction. A caller states the kind. A flag that does not state
    # one is treated as bonded, which withholds the branch rather than
    # granting it.
    sep = flag.get("separation_a")
    is_contact = flag.get("kind") in ("clash", "contact", "symm-clash")
    unresolvable = (is_contact and sep is not None
                    and maps.resolution is not None
                    and sep < maps.resolution)

    # Each branch is derived from a quantity measured above, and
    # tests/test_flag_evidence.py holds a case for each of the five.
    if worst_fofc_raw is not None and worst_fofc_raw <= REJECTED_FOFC:
        state = "actionable"
        reason = (f"the map rejects an atom here: mFo-DFc {worst_fofc} sigma "
                  f"at 2mFo-DFc {worst_2fofc} sigma. A difference peak this "
                  f"negative would be modelled, not ignored")
    elif disordered and worst_2fofc_raw < ORDERED:
        state = "accurate"
        reason = (f"the atom the map does not hold is disordered, not "
                  f"misplaced: {weakest['atom']} has B {weakest_b:.1f} "
                  f"against a model mean of {mean_b:.1f} (group mean "
                  f"{group_b:.1f}), at {worst_2fofc} sigma. The flag describes "
                  f"the data. Rebuilding would model order that was not "
                  f"observed")
    elif unresolvable and worst_2fofc_raw >= WEAK:
        state = "unsupported"
        reason = (f"every atom is supported ({worst_2fofc} sigma or better) "
                  f"and the {sep} A separation is below the {maps.resolution:.2f} A "
                  f"resolution of these data, so the two merge into one "
                  f"density feature. The map cannot say what should move")
    elif worst_2fofc_raw < WEAK:
        state = "actionable"
        reason = (f"{weakest['atom']} is below {WEAK} sigma at 2mFo-DFc "
                  f"({worst_2fofc}) without the high B that would make it "
                  f"disorder: its own B is {weakest_b:.1f} against a model "
                  f"mean of {mean_b:.1f}")
    else:
        state = "unsupported"
        reason = (f"every atom is supported ({worst_2fofc} sigma or better) "
                  f"and no difference density contradicts the model "
                  f"(worst mFo-DFc {worst_fofc}). This evidence does not "
                  f"distinguish the alternatives")

    out = {**flag, "state": state, "reason": reason, "evidence": rows,
           "group_mean_b": round(group_b, 1),
           "weakest_atom": weakest["atom"],
           "weakest_atom_b": round(weakest_b, 1),
           "model_mean_b": round(mean_b, 1) if mean_b is not None else None,
           "worst_2fofc_sigma": worst_2fofc,
           "worst_fofc_sigma": worst_fofc,
           "resolution_a": (round(maps.resolution, 2)
                            if maps.resolution is not None else None)}
    if missing:
        out["atoms_not_in_model"] = missing
        out["partial"] = (
            f"{len(missing)} of {len(named)} atom(s) this flag names are "
            f"not in the model, so the state rests on the rest")
    return out


def _rscc(res, obs_grid, calc_grid) -> float | None:
    """Correlation of observed against calculated density over a residue.

    Sampled on a 0.4 A lattice of 27 points about every heavy atom, which
    is the envelope a real-space correlation is conventionally taken over.
    Returns None where the residue has no heavy atom, or where either
    density is constant over the sample, so that a caller can report the
    residue as not measured rather than as a poor fit.
    """
    pts = []
    for a in res:
        if a.element.name == "H":
            continue
        for dx in (-0.4, 0.0, 0.4):
            for dy in (-0.4, 0.0, 0.4):
                for dz in (-0.4, 0.0, 0.4):
                    pts.append(gemmi.Position(a.pos.x + dx, a.pos.y + dy,
                                              a.pos.z + dz))
    if len(pts) < 27:
        return None
    o = [obs_grid.interpolate_value(p) for p in pts]
    c = [calc_grid.interpolate_value(p) for p in pts]
    mo, mc = sum(o) / len(o), sum(c) / len(c)
    num = sum((x - mo) * (y - mc) for x, y in zip(o, c))
    do = sum((x - mo) ** 2 for x in o) ** 0.5
    dc = sum((y - mc) ** 2 for y in c) ** 0.5
    return (num / (do * dc)) if do and dc else None


def assess_additions(st: gemmi.Structure, maps: Maps | None,
                     mean_b: float | None = None,
                     model_index: int = 0,
                     torsion_no_neighbour=()) -> dict:
    """Every non-polymer component, and whether the map supports it.

    A component modelled where there is no density is usually not flagged
    in a validation report, so triage of report flags does not reach it.
    This measures each one directly.

    Waters are not assessed here and there is no option to assess them.
    `refine.waters.triage` owns that verdict, on thresholds relative to
    the entry's own waters: over 26 entries and 8,980 waters, a fixed
    EDIAm bar removes a median 22 per cent and up to 47 per cent, and
    removes most on the best data. The absolute threshold used here is of
    the kind that result excludes for a single-atom component, so waters
    are counted in `not_assessed` and one question keeps one rule.

    The output is a measurement and a state, never a deletion. Weakly
    ordered is not spurious: a phosphate at 2.6 sigma with a high B is
    real and loosely held, and removing every component with a high B
    would strip correct models.
    """
    if maps is None:
        return {"verdict": "not_assessed",
                "reason": "no map was supplied, so no component was "
                          "assessed. This is not a pass",
                "components": [], "n_assessed": 0, "n_not_assessed": 0}

    if mean_b is None:
        mean_b = _model_mean_b(st)

    rows, skipped = [], []
    for ch in st[model_index]:
        for r in ch:
            name = r.name.strip().upper()
            if r.het_flag != "H" and name not in _SOLVENTISH:
                continue
            if name in ("HOH", "DOD", "WAT"):
                skipped.append({"comp": name, "chain": ch.name,
                                "seqid": r.seqid.num,
                                "reason": "a water: refine.waters.triage "
                                          "owns this verdict, on thresholds "
                                          "relative to this entry's own "
                                          "waters"})
                continue
            heavy = [(r, a) for a in r if a.element.name != "H"]
            if not heavy:
                skipped.append({"comp": name, "chain": ch.name,
                                "seqid": r.seqid.num,
                                "reason": "no heavy atom to measure"})
                continue
            ev = _measure(heavy, maps)
            weak = [e["atom"] for e in ev if e["map_2fofc_sigma"] < WEAK]
            below_ordered = [e["atom"] for e in ev
                             if e["map_2fofc_sigma"] < ORDERED]
            diffs = [e["map_fofc_sigma"] for e in ev
                     if e["map_fofc_sigma"] is not None]
            worst_fofc = min(diffs) if diffs else None
            gb = sum(e["b_iso"] for e in ev) / len(ev)

            # The state is derived from the number of heavy atoms below
            # `WEAK`.
            if len(weak) == len(ev):
                state = "unsupported"
            elif weak:
                state = "partially_unsupported"
            else:
                state = "supported"

            rows.append({
                "comp": name, "chain": ch.name, "seqid": r.seqid.num,
                "state": state,
                "n_atoms": len(ev),
                "atoms_below_weak": weak,
                "atoms_below_ordered": below_ordered,
                "worst_2fofc_sigma": min(e["map_2fofc_sigma"] for e in ev),
                "worst_fofc_sigma": worst_fofc,
                "mean_b": round(gb, 1),
                "model_mean_b": round(mean_b, 1) if mean_b is not None else None,
                "b_ratio": (round(gb / mean_b, 2) if mean_b else None),
                "is_solventish": name in _SOLVENTISH,
                "evidence": ev,
            })

    counts = {}
    for r in rows:
        counts[r["state"]] = counts.get(r["state"], 0) + 1

    return {
        "verdict": "measured" if rows else "nothing_to_assess",
        "components": rows,
        "n_assessed": len(rows),
        "n_not_assessed": len(skipped),
        "not_assessed": skipped,
        "by_state": counts,
        "thresholds": {"weak_sigma": WEAK, "ordered_sigma": ORDERED},
        "what_this_means":
            "a component whose atoms sit below the weak threshold is not "
            "supported by this map AT THESE COORDINATES, which does not "
            "separate a spurious addition from one modelled in the wrong "
            "place. Weakly ordered is not spurious: a high B with density "
            "present is a real group loosely held. REMOVING A COMPONENT IS "
            "THE DEPOSITOR'S CALL and nothing here does it.",
        "what_this_does_not_check":
            "waters, which refine.waters.triage owns on evidence-derived "
            "relative thresholds; and any component with no heavy atom. "
            "Both are counted in `not_assessed` rather than omitted.",
    }
