# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Refine a few residues against the data while the rest is held still.

A flagged peptide link angle cannot be corrected by rotation: the rotation
walks one component's bond graph and the fragment to move lies in the
other residue. The restraint that defines the angle is the monomer
library's own peptide link, so the operation is a refinement and not a
geometry edit.

A plain refinement is the wrong refinement. Ten unrestrained cycles on one
structure moved all three of its flagged link angles toward their ideal
and made every independent quantity worse: clashscore up by 1.15,
side-chain outliers up by 1.02 percentage points, R-free up by 0.0019,
and the overfitting gap up by 0.0106.

So the restraint is here for attribution, not to stop atoms moving. It
holds everything the operation is not about, so a local correction stays
local: the thing that changed is the thing that was freed, and no change
anywhere else is attributable to it. `anchor.py` emits the restraints, and
the count REFMAC reports as imposed is checked here, because four of five
candidate REFMAC keyword forms impose nothing while exiting 0.

Scope. This cannot establish that a correction is right. It establishes
that a correction happened, that it stayed local, and what it cost on
quantities it does not optimise. Whether the archive then clears the flag
is the validation service's to say.
"""
from __future__ import annotations

import pathlib

import gemmi

from ..safety import ReadOnlyGuard
from . import anchor, refmac


class NothingFreed(RuntimeError):
    """No residue was named to refine, so there is no operation."""


# --------------------------------------------------------------------------
# the local route of a hand correction
# --------------------------------------------------------------------------

#: A residue is refined with a corrected site where one of its heavy
#: atoms lies within this distance of a heavy atom of the site, in the
#: model before or after the correction, symmetry mates included: the
#: residues in contact with it.
NEIGHBOUR_RADIUS_A = 4.0

#: The paired-baseline comparison reads the atoms further than this from
#: every heavy atom of the corrected site, before and after.
SHIFTS_BEYOND_A = 6.0


def neighbourhood(models: list, sites: list,
                  radius: float = NEIGHBOUR_RADIUS_A) -> dict:
    """The residues a hand correction refines, and the rest, held.

    Free: each site; every residue with a heavy atom within `radius` of a
    heavy atom of a site, in any of `models` (the model before and after
    the correction), symmetry mates included; a polymer site's sequence
    neighbours, which share its peptide links; and every residue joined
    to a site by a declared covalent link. Everything else the first
    model carries is held. `sites` and the sets are `(chain, residue
    number)`.

    ON NOTHING: a site the models do not carry raises `NothingFreed`,
    because a free set without it would refine its neighbours and hold
    nothing that was corrected.
    """
    want = {(str(c), int(n)) for c, n in sites}
    free = set()
    present = None
    for path in models:
        st = gemmi.read_structure(str(path))
        st.setup_entities()
        st.setup_cell_images()
        keys = {(ch.name, r.seqid.num) for ch in st[0] for r in ch}
        if present is None:
            present = keys
        missing = sorted(want - keys)
        if missing:
            raise NothingFreed(f"{path} carries no residue "
                               f"{', '.join(f'{c}/{n}' for c, n in missing)}")
        ns = gemmi.NeighborSearch(st[0], st.cell, radius + 1.0).populate()
        for ch in st[0]:
            for r in ch:
                if (ch.name, r.seqid.num) not in want:
                    continue
                free.add((ch.name, r.seqid.num))
                if r.entity_type == gemmi.EntityType.Polymer:
                    for d in (-1, 1):
                        k = (ch.name, r.seqid.num + d)
                        if k in keys:
                            free.add(k)
                for a in r:
                    if a.element.is_hydrogen:
                        continue
                    for mk in ns.find_atoms(a.pos, "\0", radius=radius):
                        cra = mk.to_cra(st[0])
                        if cra.atom.element.is_hydrogen:
                            continue
                        free.add((cra.chain.name, cra.residue.seqid.num))
        for c in st.connections:
            if c.type != gemmi.ConnectionType.Covale:
                continue
            a = (c.partner1.chain_name, c.partner1.res_id.seqid.num)
            b = (c.partner2.chain_name, c.partner2.res_id.seqid.num)
            if a in want:
                free.add(b)
            if b in want:
                free.add(a)
    hold = sorted(present - free)
    return {"free": sorted(free), "hold": hold, "n_free": len(free),
            "n_hold": len(hold), "radius_A": radius,
            "rule": ("the corrected site, every residue with a heavy atom "
                     f"within {radius} A of one of its heavy atoms before "
                     "or after the correction (symmetry mates included), a "
                     "polymer site's sequence neighbours and every residue "
                     "covalently linked to it are refined; every other "
                     "residue is held and returned to its input "
                     "coordinates. A hand correction refines coordinates "
                     "only: every atom's isotropic residual B and occupancy "
                     "and the TLS tensors are held throughout; in a TLS "
                     "model a moved atom's written B follows the group to "
                     "its new position")}


def _heavy_keyed(path) -> dict:
    st = gemmi.read_structure(str(path))
    st.setup_entities()
    out = {}
    for ch in st[0]:
        for r in ch:
            for a in r:
                if a.element.is_hydrogen:
                    continue
                alt = a.altloc if a.altloc not in ("\0", " ") else ""
                out[(ch.name, r.seqid.num, (r.seqid.icode or "").strip(),
                     r.name, a.name, alt)] = (a.pos, r.is_water())
    return out


def shifts_beyond(model_in: str, correction_out: str, baseline_out: str,
                  site_models: list, sites: list,
                  beyond: float = SHIFTS_BEYOND_A) -> dict:
    """The per-atom shift from `model_in` to each refined output, over the
    heavy atoms further than `beyond` from every heavy atom of `sites` in
    any of `site_models`, matched by chain, number, insertion code,
    residue name, atom name and alternate location: how many were
    compared (waters among them), the 99th percentile (linear) and the
    maximum for the correction and for its paired baseline, and the
    correction's excess over the baseline in each. Reported; it decides
    nothing.

    ON NOTHING: an atom set that is empty, or missing from either
    output, is a count of zero with no percentile, not a zero shift.
    """
    import numpy as np
    want = {(str(c), int(n)) for c, n in sites}
    site_xyz = []
    for path in site_models:
        st = gemmi.read_structure(str(path))
        for ch in st[0]:
            for r in ch:
                if (ch.name, r.seqid.num) in want:
                    site_xyz += [a.pos.tolist() for a in r
                                 if not a.element.is_hydrogen]
    S = np.array(site_xyz).reshape(-1, 3)
    a, c, b = (_heavy_keyed(p) for p in (model_in, correction_out,
                                         baseline_out))
    keys = []
    for k, (pos, _w) in a.items():
        if (k[0], k[1]) in want or k not in c or k not in b:
            continue
        if len(S) and float(np.min(np.linalg.norm(
                S - np.array(pos.tolist()), axis=1))) <= beyond:
            continue
        keys.append(k)
    out = {"beyond_A": beyond, "n_atoms": len(keys),
           "n_waters": sum(1 for k in keys if a[k][1]),
           "decides": False,
           "what": ("heavy atoms further than the stated distance from "
                    "every heavy atom of the corrected site, before and "
                    "after; shift from the cycle's input to each refined "
                    "output")}
    if not keys:
        out.update({"correction": None, "baseline": None, "excess": None})
        return out
    for name, other in (("correction", c), ("baseline", b)):
        d = np.array([a[k][0].dist(other[k][0]) for k in keys])
        out[name] = {"p99_A": round(float(np.percentile(d, 99)), 4),
                     "max_A": round(float(d.max()), 4)}
    out["excess"] = {
        "p99_A": round(out["correction"]["p99_A"]
                       - out["baseline"]["p99_A"], 4),
        "max_A": round(out["correction"]["max_A"]
                       - out["baseline"]["max_A"], 4)}
    return out


def paired_baseline(model_in: str, mtz: str, out_dir: str, *,
                    correction: dict, sites: list, site_models: list,
                    hold: list, keywords=None, ncyc=None, libin: str = "",
                    observation: str = "", hold_ligands: bool = False,
                    molprobity_copy: dict | None = None,
                    positions_only: bool = False) -> dict:
    """The same refinement as the correction's, by the same local route,
    on the cycle's input without the correction: the same hold, keywords,
    cycles, dictionary and observations, and with `positions_only` the
    same coordinates-only refinement (`refmac.run`). Reported beside the correction
    with its R factors and the shift comparison (`shifts_beyond`); the
    keyword files the two runs wrote are compared, and a difference is
    recorded, because the pair then differs in more than the correction.
    The R factors recorded here decide nothing.

    The R factors recorded are the refinement program's own, initial and
    final, read from its log: they describe the model before the held
    atoms were returned to their input coordinates, and they are not the
    figures a cycle's judge recalculates on the written file. With
    `molprobity_copy` (the copy the cycle's judge measures with, passed by
    the decision loop) clashscore is measured on the cycle's input and on
    the baseline's written model, under `clashscore`; without one it is
    recorded as not measured.

    ON A FAILURE: a baseline that could not run is recorded with its
    reason under `ran: False`; nothing is compared.

    Under criteria version 10 the decision loop measures this baseline's
    written model with the judge's own instruments as the correction's
    paired twin (`orchestrate.driver.paired_twin`), and the judge decides on
    that measurement. `decides: False` is about the figures recorded here.
    """
    from . import refmac as _refmac
    rec = {"ran": False, "decides": False, "model_in": str(model_in),
           "judged_as": ("the paired twin: the decision loop measures the "
                         "written model with the judge's own instruments "
                         "(criteria version 10)")}
    try:
        base = _refmac.run(str(model_in), str(mtz), str(out_dir),
                           keywords=keywords, ncyc=ncyc, libin=libin or "",
                           observation=observation or "",
                           hold_ligands=bool(hold_ligands), hold=hold,
                           positions_only=bool(positions_only))
    except Exception as exc:                                  # noqa: BLE001
        rec["why_not"] = f"{type(exc).__name__}: {str(exc)[:600]}"
        return rec
    rec["ran"] = True
    rec["xyzout"] = base.get("xyzout")
    rec["positions_only"] = base.get("positions_only")
    for k in ("r_final", "rfree_final", "rfree_initial"):
        rec[k] = base.get(k)
        rec[f"correction_{k}"] = correction.get(k)
    rec["r_factors_are"] = (
        "the refinement program's own, initial and final, from its log, "
        "before the held atoms were returned to their input coordinates")
    if molprobity_copy is None:
        rec["clashscore"] = {"measured": False, "why_not": (
            "no MolProbity copy was supplied; the decision loop passes the "
            "copy its judge measures with")}
    else:
        try:
            from ..validate import molprobity as _mp
            cs_in = _mp.clashscore(str(model_in), copy=molprobity_copy)
            cs_out = _mp.clashscore(str(base["xyzout"]),
                                    copy=molprobity_copy)
            rec["clashscore"] = {
                "measured": True, "input": cs_in["clashscore"],
                "baseline": cs_out["clashscore"],
                "change": round(cs_out["clashscore"]
                                - cs_in["clashscore"], 2),
                "molprobity_copy": cs_out.get("molprobity_copy")}
        except Exception as exc:                              # noqa: BLE001
            rec["clashscore"] = {"measured": False, "why_not": (
                f"{type(exc).__name__}: {str(exc)[:300]}")}
    kws = []
    for run in (correction, base):
        p = pathlib.Path(str(run.get("xyzout") or "")).parent \
            / "refmac_keywords.txt"
        kws.append(p.read_text() if p.is_file() else None)
    rec["same_keywords"] = (None if None in kws else kws[0] == kws[1])
    try:
        rec["shifts"] = shifts_beyond(str(model_in),
                                      str(correction["xyzout"]),
                                      str(base["xyzout"]), site_models,
                                      sites)
    except Exception as exc:                                  # noqa: BLE001
        rec["shifts"] = {"why_not": f"{type(exc).__name__}: {exc}"}
    return rec


#: What the reported density at a hand correction is, printed beside the
#: numbers wherever they appear.
REFINED_OMIT_DEFINITION = (
    "refined omit mFo-DFc: the refined corrected model with the corrected "
    "atoms at zero occupancy, so they scatter nothing while the component "
    "stays whole for its restraints and any declared link, refined again "
    "by the same local route (the same held residues, keywords and "
    "cycles, coordinates only, every atom's isotropic residual B and "
    "occupancy and the TLS tensors held), "
    "and its DELFWT/PHDELWT read at each of those atoms' "
    "positions in the cycle's input and in the refined corrected model, in "
    "sigma: (value - mean) / sd over the map's whole cell. Reported; it "
    "decides nothing")


def refined_omit_reading(refined_model: str, original_model: str, mtz: str,
                         out_dir: str, *, chain: str, seqid: int,
                         atoms: list, hold: list, keywords=None, ncyc=None,
                         libin: str = "", observation: str = "",
                         hold_ligands: bool = False,
                         positions_only: bool = False) -> dict:
    """The density a hand correction reports (`REFINED_OMIT_DEFINITION`).

    `atoms` are the corrected atoms of chain/seqid; their hydrogens go
    with them. The omit model is the refined file with those atoms'
    `_atom_site.occupancy` set to zero, every other value and category
    kept. Removing them instead would leave a covalently linked component
    partial, and the link it declares could then not be described, so the
    omit refinement could not run on exactly the components it is most
    needed for. Returns `per_atom` ({name: {original, corrected}}), the
    two means, the map and its definition.

    ON A FAILURE: an omit refinement that could not run is recorded under
    `ran: False` with its reason, and no reading is reported.
    """
    import numpy as np
    from ..diagnose import density as _D
    from . import refmac as _refmac
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rec = {"ran": False, "decides": False,
           "definition": REFINED_OMIT_DEFINITION, "removed": sorted(atoms),
           "cycles": ncyc}
    try:
        st_ref = gemmi.read_structure(str(refined_model))
        st_org = gemmi.read_structure(str(original_model))

        def _res(st):
            return next(r for ch in st[0] if ch.name == chain for r in ch
                        if r.seqid.num == int(seqid))
        rr, ro = _res(st_ref), _res(st_org)
        heavy = set(atoms)
        gone = set(heavy)
        for h in rr:
            if h.element.is_hydrogen and any(
                    h.pos.dist(x.pos) < 1.25 for x in rr if x.name in heavy):
                gone.add(h.name)
        doc = gemmi.cif.read(str(refined_model))
        block = next(b for b in doc if b.find_values("_atom_site.id"))
        tab = block.find("_atom_site.", ["auth_asym_id", "auth_seq_id",
                                         "label_atom_id", "occupancy",
                                         "?pdbx_PDB_ins_code",
                                         "label_comp_id"])
        icode = (rr.seqid.icode or "").strip()
        ids, n_rows = set(), 0
        for row in tab:
            ins = gemmi.cif.as_string(row[4]) if row.has(4) else ""
            ins = "" if ins in ("?", ".") else ins.strip()
            if gemmi.cif.as_string(row[0]) == chain and \
                    gemmi.cif.as_string(row[1]) == str(seqid) and \
                    ins == icode and \
                    gemmi.cif.as_string(row[5]) == rr.name and \
                    gemmi.cif.as_string(row[2]) in gone:
                ids.add(gemmi.cif.as_string(row[2]))
                n_rows += 1
                row[3] = "0.00"
        if not ids:
            raise RuntimeError("no row of the corrected atoms was found")
        from ..safety import ReadOnlyGuard, safe_destination
        guard = ReadOnlyGuard()
        guard.register(refined_model)
        guard.register(original_model)
        guard.register(mtz)
        (out / "model").mkdir(exist_ok=True)
        pm = safe_destination(guard.assert_outside_inputs(out / "model"),
                              "omit_in.cif", guard)
        doc.write_file(str(pm))
        ran = _refmac.run(str(pm), str(mtz), str(out / "refine"),
                          keywords=keywords, ncyc=ncyc, libin=libin or "",
                          observation=observation or "",
                          hold_ligands=bool(hold_ligands), hold=hold,
                          positions_only=bool(positions_only))
        rec["positions_only"] = ran.get("positions_only")
        maps = _D.Maps(str(ran["hklout"]))
        # The map is the omit refinement's own: it is matched to the model
        # that refinement wrote, and read at the omitted atoms' positions
        # in the two models of the same crystal.
        maps.assert_matches_model(gemmi.read_structure(str(ran["xyzout"])),
                                  model_path=str(ran["xyzout"]))
        if maps.diff is None:
            raise RuntimeError("the omit refinement wrote no mFo-DFc")
        per = {}
        for n in sorted(heavy):
            a_o, a_c = ro.find_atom(n, "*"), rr.find_atom(n, "*")
            if a_o is None or a_c is None:
                continue
            per[n] = {"original": round(float(maps.at(a_o.pos)[1]), 3),
                      "corrected": round(float(maps.at(a_c.pos)[1]), 3)}
        rec.update({"ran": True, "map": str(ran["hklout"]),
                    "omit_model": str(pm), "atoms_at_zero_occupancy":
                    n_rows,
                    "omit_rfree_final": ran.get("rfree_final"),
                    "per_atom": per,
                    "mean_original": (round(float(np.mean(
                        [v["original"] for v in per.values()])), 3)
                        if per else None),
                    "mean_corrected": (round(float(np.mean(
                        [v["corrected"] for v in per.values()])), 3)
                        if per else None)})
    except Exception as exc:                                  # noqa: BLE001
        rec["why_not"] = f"{type(exc).__name__}: {str(exc)[:600]}"
    return rec


class NotLocal(RuntimeError):
    """REFMAC reports no harmonic restraint count, or a count of zero."""


def free_set(model: str, targets: list, neighbours: int = 1) -> dict:
    """Which residues to free, and everything else to hold.

    A target's immediate neighbours are freed with it by default,
    because a peptide link angle belongs to two residues and holding one
    of them pins the angle it is meant to correct. `neighbours=0` frees
    only what was named, which is the stricter choice.

    A target the model does not carry is listed in `missing_targets`
    rather than dropped without a record, because a dropped target makes
    the free set smaller than the caller asked for.
    """
    st = gemmi.read_structure(str(model))
    st.setup_entities()
    present = {(c.name, r.seqid.num) for c in st[0] for r in c}
    want, missing = set(), []
    for chain, num in targets:
        key = (str(chain), int(num))
        if key not in present:
            missing.append(f"{chain}/{num}")
            continue
        for d in range(-neighbours, neighbours + 1):
            k = (str(chain), int(num) + d)
            if k in present:
                want.add(k)
    hold = sorted(present - want)
    return {"free": sorted(want), "hold": hold, "missing_targets": missing,
            "n_free": len(want), "n_hold": len(hold),
            "neighbours_included": neighbours,
            "note": ("a target's neighbours are freed with it because a "
                     "peptide link angle belongs to two residues and "
                     "holding one pins the angle")}


def refine_locally(model: str, sf: str, out_dir: str, *, targets: list,
                   neighbours: int = 1, ncyc: int = 10,
                   sigma: float = 0.02, libin: str = "",
                   baseline: bool = True,
                   extra_keywords: list | None = None,
                   guard: ReadOnlyGuard | None = None, observation: str = "") -> dict:
    """Refine `targets` and their neighbours; hold everything else.

    Runs twice by default: once restrained and once not. The unrestrained
    run is the control, because held and free residues move by different
    amounts whether or not anything is restrained, so only the change in
    that ratio is evidence that the restraints bit. `baseline=False`
    skips it, and the record then carries `anchoring_effective: None`
    with the reason rather than reporting the anchoring effective.
    """
    guard = guard or ReadOnlyGuard()
    out = guard.assert_outside_inputs(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    sel = free_set(model, targets, neighbours)
    if not sel["free"]:
        raise NothingFreed(
            f"none of {targets} is in this model, so nothing would be "
            f"refined and the whole structure would be held. Missing: "
            f"{sel['missing_targets']}")

    # Extra keywords go to both arms, and they replace a default that
    # sets the same term rather than being appended after it. REFMAC
    # takes the last setting of a term, so appending `weight matrix 0.1`
    # after the default `weight AUTO` happens to work, and a term whose
    # repetition REFMAC does not resolve that way would be set twice
    # with no error. Replacing by first word is the behaviour a caller
    # can predict.
    #
    # This is what lets a caller sweep the X-ray weight: without it
    # every point of the sweep would run the default.
    extra = list(extra_keywords or [])
    base_kw = list(refmac.DEFAULT_KEYWORDS)
    for e in extra:
        first = e.split()[0].lower()
        base_kw = [k for k in base_kw if k.split()[0].lower() != first]
    kw = base_kw + extra + anchor.keywords(model, sel["hold"], sigma)
    emitted = sum(1 for k in kw if k.startswith("exte harmonic"))

    restrained = refmac.run(model, sf, str(out / "restrained"),
                            keywords=kw, ncyc=ncyc, libin=libin,
                            observation=observation, guard=guard)

    log = ""
    try:
        log = pathlib.Path(restrained["log"]).read_text(errors="replace")
    except Exception:                                    # noqa: BLE001
        pass
    imposed = anchor.restraint_count(log)
    if imposed is None:
        raise NotLocal(
            f"{emitted} harmonic restraint(s) were emitted and the log "
            f"reports no count, so whether they were imposed cannot be "
            f"established from it. The exit status does not report this.")
    if imposed == 0:
        raise NotLocal(
            f"{emitted} harmonic restraint(s) were emitted and REFMAC "
            f"reports imposing 0. The keyword was accepted and ignored, "
            f"which it does silently and with exit status 0.")

    rec = {"model": str(model), "sf": str(sf), "targets":
           [f"{c}/{n}" for c, n in targets], "selection": sel,
           "ncyc": ncyc, "sigma": sigma,
           "restraints_emitted": emitted, "restraints_imposed": imposed,
           "restrained": restrained}

    measured = anchor.displacement(model, restrained["xyzout"],
                                   sel["hold"], sel["free"])
    rec["displacement"] = measured

    if not baseline:
        rec.update({"anchoring_effective": None,
                    "anchoring_evidence": (
                        "no unrestrained control was run, so the held and "
                        "free displacements cannot be read as evidence "
                        "that the restraints bit: the two sets move by "
                        "different amounts in any case"),
                    "baseline": None})
        return rec

    # The control gets the same extras. Without them the two arms would
    # differ in two ways, the restraints and the weight, and the ratio
    # between them would not be evidence about the restraints alone.
    plain_kw = list(refmac.DEFAULT_KEYWORDS)
    for e in extra:
        first = e.split()[0].lower()
        plain_kw = [k for k in plain_kw
                    if k.split()[0].lower() != first]
    plain_kw += extra
    plain = refmac.run(model, sf, str(out / "unrestrained"),
                       keywords=plain_kw if extra else None,
                       ncyc=ncyc, libin=libin,
                       observation=observation, guard=guard)
    base = anchor.displacement(model, plain["xyzout"],
                               sel["hold"], sel["free"])
    ok, why = anchor.verify(measured, baseline=base)
    rec.update({"baseline": {"refmac": plain, "displacement": base},
                "anchoring_effective": ok, "anchoring_evidence": why})
    if not ok:
        rec["warning"] = (
            "the restraints were imposed and the held set did not move "
            "measurably less than it does without them, so this run is "
            "NOT local and nothing in it may be attributed to the freed "
            "residues")
    return rec
