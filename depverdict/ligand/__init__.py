# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Ligands: identity, density, restraints, inventory and user-directed edits.

The four questions this layer answers, and the module that answers each:

  is the modelled ligand the compound it is labelled as   `ccd`, `graph`,
                                                          `checks.ligand`
  is it supported by the experiment                       `density`
  will the next refinement keep it                        `restraints`,
                                                          `inventory`
  apply a decided fix                                     `edit`

Scope of the layer, by design:

* A ligand is not fitted into unexplained density. The blobs are reported,
  with volumes at several contour levels and a one-directional compatibility
  test, and fitting is left to Coot and phenix.ligandfit.
* A SMILES is not verified against the density. Bond order, aromaticity,
  tautomer and protonation are not observed by an ordinary X-ray experiment,
  so the comparison is on the heavy-atom skeleton, the element composition
  and, where the geometry supports it, the configuration at a stereocentre.
* A change is never accepted because a fit statistic improved. Deleting
  ligand atoms raises the correlation of what remains, lowering occupancy
  improves the fit, and adding a ligand lowers R-work, which is fitted, while
  R-free is computed on withheld reflections and may move either way.
"""
from __future__ import annotations

from . import ccd, density, edit, graph, inventory, restraints   # noqa: F401
from .ccd import CCD, CCDNotFound, Component, shared             # noqa: F401
from .inventory import LigandLost, assert_preserved, diff        # noqa: F401


def _select(insts: list, ligand: str) -> list:
    """Instances matching a selector, which may be a key or a component code.

    Both forms are accepted: the instance key `inventory` prints, such as
    `B/LIG901`, and a bare component code, which selects every copy of that
    component. An empty selector selects every instance. A selector that
    matches nothing gives an empty list, which the callers report through
    `_selector_error` so that it is not read as a model with no ligands.
    """
    if not ligand:
        return list(insts)
    return [i for i in insts if i.key == ligand or i.code == ligand]


def _selector_error(ligand: str, all_insts: list) -> dict:
    """The body of the error for a selector that matched nothing."""
    return {"error": f"ligand={ligand!r} matched none of the "
                     f"{len(all_insts)} modelled ligand(s). Give an instance "
                     f"key as inventory prints it, or a component code.",
            "available": sorted({i.key for i in all_insts}),
            "available_codes": sorted({i.code for i in all_insts})}


def identity(model: str, smiles: str = "", expect_code: str = "",
             ligand: str = "") -> dict:
    """What the modelled ligands are, and whether they match what was expected.

    `smiles` is the compound the user believes is in the crystal. It is
    resolved to a CCD code through an InChIKey comparison, and compared with
    each modelled ligand on the heavy-atom skeleton. `expect_code` does the
    same from a code instead. `ligand` restricts the comparison to one
    instance key, as `inventory` prints it, or to one component code.

    `resolved` carries, for each instance, the component that
    `identify.resolve_component` resolves from the modelled atoms, and names
    any disagreement with the declared code.

    Every comparison carries its own limit: a skeleton match is a statement
    about connectivity and elements, not about bond order, protonation or
    tautomer, none of which this experiment observes.
    """
    import gemmi
    from ..safety import ReadOnlyGuard
    from . import identify

    guard = ReadOnlyGuard()
    mp = guard.register(model)
    st = gemmi.read_structure(str(mp))
    st.setup_entities()
    all_insts = inventory.inventory(st)
    insts = _select(all_insts, ligand)

    out: dict = {"model": str(mp), "ligands": [],
                 "expected": {}, "integrity": None}
    if ligand and not insts:
        out.update(_selector_error(ligand, all_insts))
        out["integrity"] = guard.verify_unchanged()
        return out
    try:
        lib = ccd.shared()
    except ccd.CCDNotFound as e:
        out["error"] = str(e)
        out["integrity"] = guard.verify_unchanged()
        return out

    # A SMILES resolving to no CCD entry is the case of a genuinely new
    # compound, which is where the comparison is most needed, so the
    # skeleton is compared against the SMILES directly, with no
    # dictionary in between.
    smiles_graph, smiles_graph_error = None, ""
    if smiles:
        try:
            smiles_graph = graph.graph_from_smiles(smiles)
        except (ImportError, ValueError) as e:
            smiles_graph_error = f"{type(e).__name__}: {e}"

    want_codes: list = []
    if expect_code:
        want_codes = [expect_code.strip().upper()]
        out["expected"] = {"from": "code", "codes": want_codes}
    if smiles:
        try:
            res = lib.codes_for_smiles(smiles)
        except (ImportError, ValueError) as e:
            res = {"error": str(e)}
        out["expected"] = {"from": "smiles", "smiles": smiles, **res}
        want_codes += res.get("exact_matches", []) or []
        want_codes += res.get("skeleton_matches", []) or []

    for inst in insts:
        rec: dict = {"ligand": inst.key, "code": inst.code,
                     "n_heavy_atoms": inst.n_heavy,
                     "occupancies": inst.occupancies, "mean_b": inst.mean_b}
        g = graph.graph_from_residue_like(inst)
        comp = lib.get(inst.code)
        if comp is None:
            rec["in_ccd"] = False
            rec["note"] = (f"{inst.code} is not in the CCD, so there is no "
                           f"definition to compare against. That is a finding, "
                           f"not a pass.")
        else:
            rec["in_ccd"] = True
            rec["ccd_name"] = comp.name
            rec["formula"] = comp.formula
            rec["formal_charge"] = comp.formal_charge
            rec["ccd_smiles"] = comp.smiles()
            rec["against_own_code"] = graph.compare_by_name(g, comp)
            rec["chirality"] = graph.chirality(g, comp, comp.ideal_coords())
            rec["in_monomer_library"] = comp.in_monomer_library

        if want_codes:
            checks = []
            for code in dict.fromkeys(want_codes):
                target = lib.get(code)
                if target is None:
                    continue
                ref = graph.graph_from_component(target)
                cmp_ = graph.compare_by_graph(g, ref)
                cmp_["code"] = code
                # Ambiguity that is only molecular symmetry does not block a
                # renaming: an assignment among topologically indistinguishable
                # atoms is a naming convention, and the experiment cannot tell
                # them apart either.
                cmp_["rename_available"] = bool(
                    cmp_["skeleton_matches"]
                    and cmp_["ambiguity_is_symmetry_only"])
                checks.append(cmp_)
            rec["against_expected"] = checks
            if not checks:
                rec["against_expected_note"] = (
                    "The expected compound resolved to no CCD entry, so no "
                    "comparison against a dictionary definition was possible."
                    + (" The skeleton was compared against the SMILES "
                       "directly instead; see against_smiles_directly."
                       if smiles_graph is not None else
                       " Compare on formula by hand, or request a new "
                       "component."))

        if smiles and not want_codes:
            # A SMILES with no resolved code still gets a note, so the
            # absence of a comparison is stated rather than silent.
            rec["against_expected_note"] = (
                f"The SMILES resolved to no CCD entry, so there is no "
                f"dictionary definition to compare against."
                + (" The skeleton was compared against the SMILES directly "
                   "instead; see against_smiles_directly."
                   if smiles_graph is not None else
                   " Compare on molecular formula by hand, or request a new "
                   "component."))

        if smiles_graph is not None:
            cmp_ = graph.compare_by_graph(g, smiles_graph)
            # The SMILES carries no atom names, so no renaming can come out of
            # this comparison and none is offered. It answers one question:
            # is the modelled skeleton the skeleton of the compound the
            # depositor believes is there.
            cmp_["reference"] = "smiles"
            cmp_["smiles"] = smiles
            cmp_["rename_available"] = False
            cmp_["limits"] += (
                " The reference is a SMILES, which carries no atom names, so "
                "this comparison cannot propose a naming and says nothing "
                "about the names deposition validates.")
            rec["against_smiles_directly"] = cmp_
        elif smiles and smiles_graph_error:
            rec["against_smiles_directly"] = {
                "error": smiles_graph_error,
                "note": "The SMILES could not be turned into a skeleton, so "
                        "no direct comparison was made. This is not a pass.",
            }
        out["ligands"].append(rec)

    out["integrity"] = guard.verify_unchanged()
    out["limits"] = (
        "Heavy-atom skeleton, elements and chiral volume only. Bond order, "
        "aromaticity, tautomer and protonation are not observed at ordinary "
        "resolution and are not compared. A skeleton match does not mean the "
        "deposited bond orders are right, and a mismatch in them would not "
        "appear here.")
    # What each modelled component is, resolved from its atom names,
    # element composition and geometry by `identify.resolve_component`,
    # in addition to the comparison against an expectation above.
    #
    # The field is additive, so a caller reading `ligands` or `expected`
    # is unaffected. A resolver that raises is reported as having raised,
    # because a failed resolution and an instance with no entry are
    # different states and only one of them is about the structure.
    out["resolved"] = []
    for inst in insts:
        # `inventory` yields `Instance` objects, so the fields are read as
        # attributes.
        _ch, _seq = inst.chain, inst.seqid
        _code = inst.code
        if _ch is None or _seq is None or not _code:
            continue
        try:
            _r = identify.resolve_component(str(mp), _ch, _seq, _code)
        except Exception as exc:                              # noqa: BLE001
            out["resolved"].append({
                "ligand": inst.key, "declared": _code,
                "error": f"{type(exc).__name__}: {exc}",
                "what_this_does_not_say": (
                    "that the declared code is right. The resolver "
                    "raised, so nothing was established")})
            continue
        _row = {"ligand": inst.key, "declared": _code,
                "decided": _r.get("decided"),
                "code": _r.get("code"),
                "separated_by": _r.get("separated_by"),
                "basis": _r.get("basis")}
        for k in ("formula", "ring", "ring_shape", "candidates",
                  "candidates_not_considered", "dictionary_read", "why"):
            if _r.get(k) is not None:
                _row[k] = _r[k]
        # A resolved code that differs from the declared one is named in a
        # field of its own, so that it is not overlooked among the matches.
        if _r.get("decided") and _r.get("code") \
                and str(_r["code"]).upper() != str(_code).upper():
            _row["declared_code_disagrees"] = (
                f"the file declares {_code} and the measurements "
                f"resolve to {_r['code']}")
        _row["what_this_settles"] = (
            "the component whose connectivity and composition the "
            "modelled atoms match. It does NOT settle bond order, "
            "protonation or tautomer, none of which this experiment "
            "sees")
        out["resolved"].append(_row)

    return out


def assess(model: str, maps: str = "", ligand: str = "",
           blobs: bool = True, expect_heavy_atoms: int = 0) -> dict:
    """Density assessment for every ligand, plus the unmodelled blobs.

    Needs map coefficients from a refinement (FWT/PHWT, and DELFWT/PHDELWT
    for the blobs). Without them this returns the inventory with `density`
    set to None and a statement that no density evidence was available, so
    that no verdict is returned without a measurement behind it.
    """
    import gemmi
    from ..diagnose.density import Maps
    from ..safety import ReadOnlyGuard

    guard = ReadOnlyGuard()
    mp = guard.register(model)
    st = gemmi.read_structure(str(mp))
    st.setup_entities()
    all_insts = inventory.inventory(st)
    insts = _select(all_insts, ligand)
    if ligand and not insts:
        return {"model": str(mp), "maps": maps,
                **_selector_error(ligand, all_insts)}
    out: dict = {"model": str(mp), "maps": maps,
                 "inventory": [i.summary() for i in insts]}
    if not maps:
        out["density"] = None
        out["why"] = ("no map coefficients given, so there is no density "
                      "evidence. A ligand cannot be judged without it, and "
                      "this is not a pass.")
        out["integrity"] = guard.verify_unchanged()
        return out

    guard.register(maps)
    m = Maps(maps)
    # A map path alone does not say which crystal it describes, nor which
    # coordinates it was computed from.
    m.assert_matches_model(st, model_path=str(model))
    calc = density.calculated_map(st, m.best, m.resolution)
    baseline = density.residue_baseline(st, m, calc)
    # Measured once per structure: the per-atom threshold that decides the one
    # density verdict promoted to a blocker comes from this map's own empty
    # space, not from a constant.
    solvent = density.solvent_baseline(st, m)
    # The shape of the comparison comes from the same empty space. A
    # ligand's atoms are not independent samples of a correlated map, so the
    # count that solvent alone would put above the threshold is measured by
    # dropping this ligand's own shape into empty space rather than assumed
    # binomial. Built once per structure and reused for every ligand.
    empty = density.EmptySpace(st)
    out["resolution_of_maps"] = round(m.resolution, 2)
    out["residue_baseline"] = {k: v for k, v in baseline.items()
                               if k != "values"}
    out["solvent_baseline"] = solvent
    out["empty_space"] = {"origins": len(empty.origins),
                          "points_tried": empty.points_tried,
                          "clearance_A": empty.clearance,
                          "usable": empty.usable}
    out["density"] = [density.assess_instance(i, st, m, calc, baseline,
                                              solvent, empty)
                      for i in insts]
    if blobs:
        out["unmodelled_density"] = density.unmodelled_blobs(
            st, m, ligands=inventory.inventory(st))
        if expect_heavy_atoms:
            # Every blob row, at every contour level, is compared with
            # the expected compound. `unmodelled_blobs` files its rows
            # under `levels[<level>]["blobs"]`, because a blob's volume
            # depends on the contour, so each level's rows carry their
            # own comparison. The comparison runs one way: too small is
            # below the capacity bar, which is not calibrated and is not
            # a refutation; large enough supports nothing.
            for _lv in (out["unmodelled_density"].get("levels")
                        or {}).values():
                for b in (_lv or {}).get("blobs") or []:
                    b["room_for_expected"] = density.room_for(
                        b["volume_A3"], expect_heavy_atoms)
    out["integrity"] = guard.verify_unchanged()
    return out
