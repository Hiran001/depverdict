#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""All-atom real-space refinement, through Coot's own minimiser.

`real_space` rotates torsions, so it cannot change a bond angle, move a
backbone or correct a planarity. Flags of those kinds, and real-space
outliers on residues for which no better rotamer exists, need an
all-atom refinement against the map, restrained by the monomer library,
which is the operation a person drives in Coot.

`coot-mini-rsr` is that engine, standalone: the same
`restraints_container_t` Coot's "real space refine" drives, minimising
the map gradient against bond, angle, plane, chirality and non-bonded
restraints. Wrapping it follows the choice this package makes for
REFMAC: the refinement used here is the one other results come from.

Three measured properties of the engine decide the design:

  * **It aborts on a component whose group its geometry library does
    not know.** With EDO, PEG, SO4, 1PE, GOL and CD present it stops in
    `protein_geometry::get_group` and writes nothing. `refine_flagged`
    therefore gives it a model from which every chain without a polymer
    residue has been removed, and its targets are polymer residues.
    `refit_ligand` supplies the component's dictionary through
    `--dictin` instead.
  * **Hydrogens are accepted.** A protein model with hydrogens refines.
  * **A single-residue request moves that residue only.** In one test
    it moved 20 atoms, every one of them in the residue asked for, the
    largest by `0.338` A, with the neighbours held. A refinement is
    therefore attributable to the residue the report flagged, and can
    be accepted or declined per flag.

`refine_flagged` returns coordinates through the original mmCIF, never
through a PDB round trip. mini-rsr reads and writes PDB, which cannot
carry the header a deposition needs, so the refined positions are
matched to the original document by atom identity and written as row
edits, as the covalent route does. `refit_ligand` judges a refit of one
component and leaves its result as PDB files.
"""
from __future__ import annotations

import pathlib
import subprocess

import gemmi

from .. import ccp4
from ..diagnose import density as D

#: The map gradient's weight against the geometry restraints. mini-rsr's
#: own default. Raising it fits the map harder at the cost of geometry,
#: so the value is named here and recorded in every result.
WEIGHT = 60.0

#: The gain in the residue's mean 2mFo-DFc, over every heavy atom,
#: required before a refinement is kept.
#:
#: The measure differs from the one `real_space` and `density_fit` use.
#: Those two turn torsions, so only side-chain atoms move and the weakest
#: side-chain atom is what their change claims to improve. This operation
#: refines every atom of the residue, main chain included, against the
#: map under geometry restraints, and what it claims is that the residue
#: as a whole fits the map better. Scored on the weakest side-chain atom,
#: a refinement that moves a backbone carbonyl into density while a
#: lysine tip leaves it would read as a loss, as 11 of 14 residues on one
#: test structure did. The condition is the one that matches the claim.
MIN_GAIN_SIGMA = 0.30

#: A mean is a summary, and a summary can rise while one member falls out
#: of its density entirely. No atom may lose more than this, whatever the
#: mean does, so the gain cannot be bought by sacrificing an atom.
MAX_ATOM_LOSS_SIGMA = 0.50

#: A move larger than this is reported and declined rather than taken. A
#: real-space refinement that walks an atom this far has not refined it,
#: it has rebuilt it, and rebuilding is a decision for a person.
MAX_SHIFT_A = 1.0


class MiniRsrUnavailable(RuntimeError):
    """coot-mini-rsr is not installed, so nothing was refined."""


def find_mini_rsr() -> str:
    """Locate the binary, or raise `MiniRsrUnavailable`."""
    import shutil

    w = shutil.which("coot-mini-rsr")
    if w:
        return w
    try:
        root = pathlib.Path(ccp4.root())
    except Exception as exc:                                # noqa: BLE001
        raise MiniRsrUnavailable(
            f"coot-mini-rsr is not on PATH and CCP4 could not be located "
            f"({type(exc).__name__}), so no real-space refinement can "
            f"run. NOTHING was refined.") from exc
    cand = root / "bin" / "coot-mini-rsr"
    if cand.is_file():
        return str(cand)
    raise MiniRsrUnavailable(
        f"coot-mini-rsr is not on PATH and is not at {cand}, so no "
        f"real-space refinement can run. NOTHING was refined.")


def polymer_pdb(model, dest: pathlib.Path) -> dict:
    """The chains that hold a polymer, as a PDB mini-rsr can read.

    `model` is a path, or a `gemmi.Structure`, which is copied and left
    unchanged, so a caller holding edits in memory refines the model as
    it now stands.

    A chain with no polymer residue is removed, because mini-rsr aborts
    on a component whose group its geometry library does not know and
    the residues a report flags are polymer residues. A non-polymer
    component inside a polymer chain is removed for the same reason: a
    ligand covalently bound to the protein is recorded in the protein's
    chain, and the engine aborts on it however far it is from the
    residue being refined. Waters stay, because the engine knows them.
    The chains and residues removed are named in the result, which shows
    that the refinement had no opportunity to move them.
    """
    st = (model.clone() if isinstance(model, gemmi.Structure)
          else gemmi.read_structure(str(model)))
    st.setup_entities()
    kept, dropped, residues_dropped = [], [], []
    for mo in st:
        for ch in list(mo):
            poly = ch.get_polymer()
            if len(poly) == 0:
                dropped.append((ch.name, len(ch)))
                mo.remove_chain(ch.name)
                continue
            kept.append((ch.name, len(poly)))
            in_poly = {(r.seqid.num, r.seqid.icode) for r in poly}
            for i in reversed(range(len(ch))):
                r = ch[i]
                if ((r.seqid.num, r.seqid.icode) in in_poly
                        or r.is_water()):
                    continue
                residues_dropped.append((ch.name, r.seqid.num, r.name))
                del ch[i]
    st.setup_entities()
    st.write_pdb(str(dest))
    return {"pdb": str(dest),
            "chains_kept": kept, "chains_dropped": dropped,
            "residues_dropped": residues_dropped,
            "why_dropped": ("mini-rsr aborts in protein_geometry::"
                            "get_group on a component whose group it "
                            "does not know, so a non-polymer chain is "
                            "left out and is never moved")}


def _fit(res, maps) -> dict:
    """Every heavy atom's 2mFo-DFc, keyed by (name, altloc), and the mean.

    The key includes the altloc because a residue with alternates has
    two atoms of the same name. Keyed by name alone, one conformer's
    value would overwrite the other's and the before and after
    comparison would pair atoms from different conformations.
    `density._conformers` separates conformers for the same reason.

    Returns {} for a residue with no heavy atom, which the caller
    treats as not measurable rather than as no change.
    """
    per = {}
    for a in res:
        if a.element.name == "H":
            continue
        b, _ = maps.at(a.pos)
        per[(a.name, a.altloc)] = b
    if not per:
        return {}
    return {"per_atom": per, "mean": sum(per.values()) / len(per),
            "n_atoms": len(per)}


def _worst_loss(before: dict, after: dict) -> tuple:
    """The largest fall of any single atom, and which atom it was.

    Only atoms present in both are compared. The number compared is
    returned as well, so that the caller can report an atom present in
    one and not the other instead of scoring it against a default.
    """
    shared = set(before) & set(after)
    if not shared:
        return None, None, 0
    losses = [(before[k] - after[k], k) for k in shared]
    loss, key = max(losses, key=lambda t: t[0])
    return loss, key, len(shared)


def refine_one(pdb_in: pathlib.Path, pdb_out: pathlib.Path, mtz: str,
               chain: str, resno: int, *, weight: float = WEIGHT,
               f_col: str = "FWT", phi_col: str = "PHWT",
               exe: str | None = None, timeout: int = 600,
               dictin: str = "", resno_end: int | None = None) -> dict:
    """Refine one residue, or the residues `resno` to `resno_end`, and
    return what the run did.

    A run that leaves no output file is reported as `ran: False` with
    its return code. mini-rsr can abort and write nothing, and a missing
    output is not a refinement that changed nothing.
    """
    exe = exe or find_mini_rsr()
    last = resno if resno_end is None else int(resno_end)
    argv = [exe, "--pdbin", str(pdb_in), "--pdbout", str(pdb_out),
            "--hklin", str(mtz), "--f", f_col, "--phi", phi_col,
            "--chain-id", chain,
            "--resno-start", str(resno), "--resno-end", str(last),
            "--weight", str(weight)]
    # `--dictin` is what allows a ligand to be refined. Without it
    # mini-rsr aborts in protein_geometry::get_group on a component whose
    # group it does not know, which is why `polymer_pdb` removes every
    # chain without a polymer. Given the dictionary the component was
    # refined against, the same engine handles it.
    if dictin:
        argv += ["--dictin", str(dictin)]
    # Run through `ccp4.run`, which sources the CCP4 setup script. As a
    # bare subprocess mini-rsr inherits the caller's environment, and
    # without CLIBD_MON it reads no monomer library and ends on a
    # segmentation fault, return code -11.
    how = "direct"
    try:
        r, how = ccp4.run(argv, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"ran": False,
                "why": f"coot-mini-rsr did not finish in {timeout} s"}
    except Exception as exc:                                # noqa: BLE001
        return {"ran": False,
                "why": f"coot-mini-rsr could not be started: "
                       f"{type(exc).__name__}: {exc}"}
    if not pdb_out.is_file():
        tail = ((r.stdout or "") + (r.stderr or "")).strip().splitlines()
        return {"ran": False,
                "returncode": r.returncode,
                "why": (f"coot-mini-rsr exited {r.returncode} and wrote no "
                        f"output. This is a CRASH and not a refinement "
                        f"that changed nothing."),
                "said": tail[-3:] if tail else [],
                "entered_ccp4_by": how}
    return {"ran": True, "returncode": r.returncode,
            "weight": weight, "argv": argv, "entered_ccp4_by": how}


def refine_flagged(model: str, maps: str, out_dir: str, *, targets,
                   weight: float = WEIGHT,
                   min_gain: float = MIN_GAIN_SIGMA,
                   max_shift: float = MAX_SHIFT_A,
                   max_atom_loss: float = MAX_ATOM_LOSS_SIGMA,
                   apply: bool = False, guard=None,
                   molprobity_gate: bool = True,
                   require_molprobity: bool = False,
                   molprobity_copy: dict | None = None) -> dict:
    """Refine each targeted residue, score it, and optionally write.

    `targets` is an iterable of (chain, seqid). Each is refined alone, so
    every atom that moves belongs to the residue the report flagged and
    the result can be accepted or declined per flag.

    A residue is kept only where the mean 2mFo-DFc over its heavy atoms
    gains at least `min_gain` sigma, no single atom falls by more than
    `max_atom_loss`, no atom moved further than `max_shift`, and no new
    clash was created. The shift limit is there because a real-space
    refinement that moves an atom by an Angstrom has rebuilt it, which
    is a decision for a person.

    With `apply` false no model is written and the record is a
    proposal. The record, `coot_rsr.json`, and the work files are
    written to `out_dir` in both cases.

    A write is gated on MolProbity. The model is written to a staged
    name, `molprobity.clashscore` and `molprobity.rotalyze` are run on
    it and on the model it came from, and the staged file is discarded
    where the gate returns `REFUSE` because either quantity rose. The
    two programs take no part in choosing which residue is tried, since
    the acceptance condition above is a map and a contact measure. They
    do decide whether the result is kept, so a later comparison of the
    same two quantities on the same pair of files repeats this gate and
    is not an independent instrument. The gate is on the whole model
    because per-residue conditions do not bound a whole-model quantity:
    a model can satisfy them at every residue moved and still have a
    higher clashscore.

    `molprobity_gate=False` switches the gate off and is recorded as
    `verdict: NOT_RUN`. `require_molprobity=True` turns an absent
    toolchain into a raise rather than a `COULD_NOT_RUN` verdict.
    Without it, a machine with no CCP4 writes the model and the record
    states that nothing was measured, which is not a pass.
    `molprobity_copy` is the MolProbity copy the gate runs; without one
    the gate selects as `validate.molprobity.select()` does.
    """
    import json

    from ..safety import ReadOnlyGuard, safe_destination
    from ..validate import molprobity as _mp
    from .fix import _overlaps, _worst_overlap, CLASH
    from .fix import _write_positions_into_document

    exe = find_mini_rsr()
    guard = guard or ReadOnlyGuard()
    m = guard.register(model)
    guard.register(maps)
    out = guard.assert_outside_inputs(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    work = out / "rsr_work"
    work.mkdir(exist_ok=True)

    # The document is held open and edited at the end, so the header a
    # deposition needs never passes through a PDB.
    doc = gemmi.cif.read(str(m))
    block = next((b for b in doc if b.find_values("_atom_site.id")), None)
    if block is None:
        raise ValueError(f"{m} carries no _atom_site loop")
    cats_before = set(block.get_mmcif_category_names())

    poly = polymer_pdb(str(m), work / "polymer.pdb")
    maps_obj = D.Maps(str(maps))

    # The structure the refinement reads and the one that is written are
    # the same object, so an accepted refinement carries into the next.
    st = gemmi.read_structure(str(work / "polymer.pdb"))
    # The frame is compared as soon as a model exists. `polymer.pdb` is
    # written from the input model and carries its cell, so this is the
    # same comparison the input would give.
    maps_obj.assert_matches_model(st)
    st.setup_entities()
    st.setup_cell_images()

    applied, declined, crashed, moved_keys = [], [], [], set()
    for chain, resno in sorted(set((str(c), int(n)) for c, n in targets)):
        ch = next((c for c in st[0] if c.name == chain), None)
        res = next((r for r in ch if r.seqid.num == resno), None) \
            if ch else None
        if res is None:
            declined.append({"chain": chain, "seqid": resno,
                             "declined": "the residue is not in the "
                                         "polymer this refines"})
            continue
        before_pos = {(a.name, a.altloc):
                      gemmi.Position(a.pos.x, a.pos.y, a.pos.z)
                      for a in res}
        before_fit = _fit(res, maps_obj)
        worst_before = max(
            _overlaps(st, list(res), res, ns=None,
                      chain_name=chain).values(), default=0.0)

        cur = work / f"cur_{chain}_{resno}.pdb"
        st.write_pdb(str(cur))
        nxt = work / f"out_{chain}_{resno}.pdb"
        if nxt.exists():
            nxt.unlink()
        run = refine_one(cur, nxt, str(maps), chain, resno,
                         weight=weight, exe=exe)
        if not run.get("ran"):
            crashed.append({"chain": chain, "seqid": resno, **run})
            continue

        ref = gemmi.read_structure(str(nxt))
        ref.setup_entities()
        rch = next((c for c in ref[0] if c.name == chain), None)
        rres = next((r for r in rch if r.seqid.num == resno), None) \
            if rch else None
        if rres is None:
            crashed.append({"chain": chain, "seqid": resno, "ran": True,
                            "why": "the refined file does not carry this "
                                   "residue, so nothing could be read "
                                   "back"})
            continue
        new = {(a.name, a.altloc):
               gemmi.Position(a.pos.x, a.pos.y, a.pos.z)
               for a in rres}
        shifts = {k: before_pos[k].dist(new[k])
                  for k in before_pos if k in new}
        biggest = max(shifts.values(), default=0.0)

        # Applied in memory to score it, then kept or restored.
        for a in res:
            if (a.name, a.altloc) in new:
                a.pos = new[(a.name, a.altloc)]
        after_fit = _fit(res, maps_obj)
        worst_after = _worst_overlap(st, list(res), res, ns=None,
                                     chain_name=chain)

        row = {"chain": chain, "seqid": resno, "comp": res.name,
               "weight": weight,
               "atoms_refined": len(shifts),
               "largest_shift_A": round(biggest, 3),
               "worst_overlap_before": round(worst_before, 3),
               "worst_overlap_after": round(worst_after, 3)}

        # The measure is the whole residue, because the operation moves
        # the whole residue. Every heavy atom moved, so the claim under
        # test is that the residue fits the map better, and the mean
        # over its heavy atoms is that claim. The per-atom guard below
        # keeps the mean from rising at the cost of one atom leaving
        # its density.
        base = before_fit.get("mean")
        got = after_fit.get("mean")
        gain = (None if base is None or got is None else got - base)
        loss, loss_key, n_shared = (None, None, 0)
        if before_fit and after_fit:
            loss, loss_key, n_shared = _worst_loss(
                before_fit["per_atom"], after_fit["per_atom"])
        row.update({
            "n_heavy_atoms": before_fit.get("n_atoms"),
            "mean_sigma_before": None if base is None else round(base, 3),
            "mean_sigma_after": None if got is None else round(got, 3),
            "gain_sigma": None if gain is None else round(gain, 3),
            "n_atoms_compared": n_shared,
            "worst_atom_loss_sigma": None if loss is None else round(loss, 3),
            "worst_atom_loss_atom": None if loss_key is None else loss_key[0],
        })

        why = None
        if biggest > max_shift:
            why = (f"an atom moved {biggest:.3f} A, past the {max_shift} "
                   f"this takes without a person looking. A refinement "
                   f"that moves an atom this far has rebuilt it.")
        elif worst_after > CLASH and worst_after > worst_before:
            why = (f"the refinement creates a clash: worst overlap "
                   f"{worst_before:.3f} to {worst_after:.3f} A, past the "
                   f"{CLASH} at which a contact is a clash")
        elif gain is None:
            why = ("no heavy atom of this residue could be read in the "
                   "map before or after, so nothing was established")
        elif n_shared != before_fit.get("n_atoms"):
            why = (f"{n_shared} of {before_fit.get('n_atoms')} heavy "
                   f"atoms came back from the refinement, so the "
                   f"before and after are not the same set and the "
                   f"comparison was not made")
        elif loss is not None and loss > max_atom_loss:
            why = (f"the mean rises {gain:+.3f} sigma but {loss_key[0]} "
                   f"falls {loss:.3f}, past the {max_atom_loss} any one "
                   f"atom may lose. A mean is a summary and this one is "
                   f"paid for by one atom leaving its density.")
        elif gain < min_gain:
            why = (f"the residue mean goes {base:.3f} to {got:.3f} "
                   f"sigma over {before_fit.get('n_atoms')} heavy atoms, "
                   f"a gain of {gain:+.3f}, under the {min_gain} this "
                   f"requires")
        if why:
            for a in res:
                if (a.name, a.altloc) in before_pos:
                    a.pos = before_pos[(a.name, a.altloc)]
            row["declined"] = why
            declined.append(row)
            continue

        row["applied"] = True
        row["because"] = (
            f"the residue mean rises {base:.3f} to {got:.3f} sigma over "
            f"{before_fit.get('n_atoms')} heavy atoms, a gain of "
            f"{gain:+.3f}, with no atom losing more than "
            f"{0.0 if loss is None else max(loss, 0.0):.3f}, none moving "
            f"more than {biggest:.3f} A, and no new clash")
        for a in res:
            k = (a.name, a.altloc)
            if k in new and before_pos[k].dist(new[k]) > 1e-9:
                moved_keys.add((
                    (str(getattr(st[0], "num", 1) or 1), chain, resno,
                     (res.seqid.icode or "").strip(),
                     res.name.strip().upper(), a.name,
                     a.altloc if a.altloc not in ("", "\x00") else ""),
                    a))
        applied.append(row)

    rec = {"model": str(m), "maps": str(maps), "engine": exe,
           "weight": weight, "min_gain_sigma": min_gain,
           "max_atom_loss_sigma": max_atom_loss,
           "measure": ("the mean 2mFo-DFc over every heavy atom of the "
                       "residue, which is what an all-atom real-space "
                       "refinement claims to improve, guarded so no one "
                       "atom may fall more than max_atom_loss_sigma"),
           "max_shift_A": max_shift,
           "polymer": poly,
           "n_targets": len(set((str(c), int(n)) for c, n in targets)),
           "operations_applied": applied,
           "operations_declined": declined,
           "runs_that_crashed": crashed,
           "atoms_moved": len(moved_keys),
           "what_this_does_not_establish": (
               "that a refined conformation is correct, nor that a "
               "report's real-space score will fall. The report is the "
               "only thing that says what the archive makes of it.")}

    if crashed:
        rec["NOT_FULLY_TESTED"] = (
            f"{len(crashed)} residue(s) could not be refined because the "
            f"engine crashed or wrote nothing. They are counted in "
            f"NEITHER applied nor declined, because nothing was "
            f"established about them.")

    rec["molprobity_gate_requested"] = bool(molprobity_gate)
    rec["molprobity_required"] = bool(require_molprobity)
    if apply and applied:
        written = _write_positions_into_document(block, st, moved_keys)
        lost = sorted(cats_before - set(block.get_mmcif_category_names()))
        if lost:
            raise RuntimeError(
                f"the edit would have dropped these mmCIF categories: "
                f"{', '.join(lost)}. Nothing was written.")
        dest = safe_destination(out, pathlib.Path(m).stem + "_rsr.cif",
                                guard)
        # Staged, judged, then promoted, so the output path never holds
        # a model that failed the gate. The staged file is removed on
        # every exit that is not a promotion. The name is the one the
        # covalent writer uses: a leading dot keeps it out of a glob for
        # the output, and the extension is kept because the staged file
        # is read back by a program that decides format from it.
        staged = safe_destination(out, ".candidate." + dest.name, guard)
        doc.write_file(str(staged))
        try:
            verdict = _mp.verdict_for_write(
                str(m), str(staged),
                run=molprobity_gate, require=require_molprobity,
                copy=molprobity_copy)
        except BaseException:
            staged.unlink(missing_ok=True)
            raise
        rec["molprobity"] = verdict
        if verdict["verdict"] == _mp.REFUSE:
            staged.unlink(missing_ok=True)
            rec["output"] = None
            rec["written"] = False
            rec["atom_rows_rewritten"] = written
            rec["state"] = (
                f"THE WRITE WAS REFUSED. {len(applied)} residue(s) were "
                f"refined and the model that came out is worse by "
                f"MolProbity's own measure: {verdict['why']}. Nothing "
                f"was written.")
            rec["inputs_unchanged"] = guard.verify_unchanged()
        else:
            staged.replace(dest)
            rec.update({"output": str(dest), "written": True,
                        "atom_rows_rewritten": written,
                        "mmcif_categories_lost": lost,
                        "inputs_unchanged": guard.verify_unchanged()})
    else:
        rec["output"] = None
        rec["written"] = False
        # The empty answer is recorded as well. "Nothing was written,
        # so nothing was compared" and "the models were compared" are
        # different states, and the record says which one applies.
        rec["molprobity"] = {
            "verdict": _mp.NOT_APPLICABLE,
            "why": ("no model was written, so there was no 'after' to "
                    "measure. Nothing was compared and nothing is "
                    "claimed about either quantity.")}
        rec["state"] = ("nothing was written: "
                        + ("no residue qualified" if apply
                           else "this run was asked to report only"))

    p = safe_destination(out, "coot_rsr.json", guard)
    p.write_text(json.dumps(rec, indent=1, default=str) + "\n")
    rec["record"] = str(p)
    return rec


#: A refit may not raise MolProbity's clashscore by more than this. The
#: strongest acceptance arm, because mini-rsr's non-bonded term reaches
#: only its own --radius, so a contact outside that is outside what the
#: refit optimises. Zero tolerance would reject on rounding, so the
#: bound is small and non-zero.
MAX_CLASHSCORE_RISE = 0.05

#: A refit may not push a bond across |Z| 2 that was inside it, against
#: the dictionary the component was refined with. This arm is weak:
#: mini-rsr is restrained, so geometry is partly its own objective.
GEOMETRY_BAR_Z = 2.0


def ligand_and_polymer_pdb(model: str, dest: pathlib.Path, comp: str) -> dict:
    """The ATOM-flagged residues plus every copy of one component, as a PDB.

    Every other residue carrying the HETATM flag is left out: waters,
    other non-polymer components, and a modified residue within a
    polymer where it is flagged HETATM. mini-rsr aborts on a component
    whose group it does not know, and `--dictin` supplies one
    dictionary, so a second unknown component would abort the run.
    Hydrogens are removed. What was left out is counted in the result,
    so that a residue the refinement had no opportunity to move does
    not read as one it left unchanged.
    """
    src = gemmi.read_structure(str(model))
    src.setup_entities()
    want = comp.strip().upper()
    kept, dropped = [], []

    def unwanted(r) -> bool:
        name = r.name.strip().upper()
        if name == want:
            return False
        return r.het_flag == "H" or name in ("HOH", "DOD", "WAT")

    # A fresh structure is built rather than residues deleted in place.
    # Clearing a chain through the binding frees its residues, so
    # re-adding them from a list read before the clear is a
    # use-after-free, which raises `MemoryError: std::bad_alloc`.
    # Copying forward avoids it.
    st = gemmi.Structure()
    st.name = src.name
    st.spacegroup_hm = src.spacegroup_hm
    st.cell = src.cell
    st.resolution = src.resolution
    for mi, mo in enumerate(src, start=1):
        # gemmi.Model carries `num`, not `name`, in 0.7.5.
        nm = gemmi.Model(str(getattr(mo, "num", mi)))
        for ch in mo:
            nc = gemmi.Chain(ch.name)
            n_in = 0
            for r in ch:
                if unwanted(r):
                    dropped.append((ch.name, r.seqid.num, r.name))
                    continue
                nc.add_residue(r)
                n_in += 1
            if n_in:
                nm.add_chain(nc)
                kept.append((ch.name, n_in))
        st.add_model(nm)
    st.setup_entities()
    st.remove_hydrogens()
    st.write_pdb(str(dest))
    n_target = sum(1 for mo in st for ch in mo for r in ch
                   if r.name.strip().upper() == want)
    if not n_target:
        raise MiniRsrUnavailable(
            f"no residue named {comp} survived into {dest}, so there is "
            f"nothing to refit. A refit over nothing must not report a "
            f"result")
    return {"pdb": str(dest), "chains_kept": kept,
            "copies_of_target": n_target,
            "n_dropped": len(dropped),
            "why_dropped": ("mini-rsr aborts on a component whose group it "
                            "does not know and --dictin supplies one "
                            "dictionary, so waters and any other "
                            "non-polymer component are left out and are "
                            "never moved by this operation")}


def _bond_z(res, rt) -> list:
    """Every evaluable bond's Z for one residue against a dictionary."""
    at = {a.name: a for a in res}
    out = []
    for b in rt.bonds:
        n1, n2 = b.id1.atom, b.id2.atom
        if n1 in at and n2 in at and b.esd:
            out.append(((at[n1].pos.dist(at[n2].pos) - b.value) / b.esd,
                        n1, n2))
    return out


def refit_ligand(model: str, maps: str, out_dir: str, *, comp: str,
                 dictin: str, weight: float = WEIGHT,
                 timeout: int = 900, clashscore_before: float | None = None,
                 clashscore_after: float | None = None) -> dict:
    """Refit every copy of one component into the map, and judge the result.

    **The density fit is not the judge here.** A real-space refit
    optimises map fit, so an improved map fit shows only that the
    optimiser ran: the selector and the judge would be one instrument.
    The density numbers are reported as the objective, and acceptance
    rests on these arms:

    - no atom may lose more than `MAX_ATOM_LOSS_SIGMA`, per atom rather
      than as a mean, because a bound on a summary is not a bound on its
      members;
    - no bond may cross `GEOMETRY_BAR_Z` that was inside it, a weak arm
      because mini-rsr is restrained;
    - no atom may move further than `MAX_SHIFT_A`;
    - MolProbity's clashscore may not rise by more than
      `MAX_CLASHSCORE_RISE`. This is the strongest arm. The caller
      supplies both values, because a MolProbity run takes minutes and
      belongs to the caller's own sequencing. **Omitting them leaves
      the verdict `undecided`, never accepted.**

    The outputs are PDB files in `out_dir`, holding the residues
    `ligand_and_polymer_pdb` keeps, and no file is written outside
    `out_dir`. The refit output is kept whatever the verdict, so that a
    refusal can be inspected.
    """
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    exe = find_mini_rsr()

    pdb_in = out / f"refit_{comp}_in.pdb"
    prep = ligand_and_polymer_pdb(model, pdb_in, comp)

    m = D.Maps(str(maps))   # the module already reaches Maps through D
    ml = gemmi.MonLib()
    ml.read_monomer_doc(gemmi.cif.read(dictin))
    rt = None
    for name, c in ml.monomers.items():
        if name.strip().upper() == comp.strip().upper():
            rt = c.rt
    if rt is None:
        raise MiniRsrUnavailable(
            f"{dictin} defines no component {comp}, so mini-rsr would be "
            f"given a dictionary for something the model does not name")

    st_before = gemmi.read_structure(str(pdb_in))
    # The frame is settled before anything is sampled. `pdb_in` is
    # written from the input model and carries its cell.
    m.assert_matches_model(st_before)
    st_before.setup_entities()
    targets = [(ch.name, r.seqid.num) for ch in st_before[0] for r in ch
               if r.name.strip().upper() == comp.strip().upper()]

    copies, refused = [], 0
    pdb_cur = pdb_in
    for i, (chain, resno) in enumerate(targets):
        pdb_out = out / f"refit_{comp}_{chain}{resno}.pdb"
        before_st = gemmi.read_structure(str(pdb_cur))
        before_st.setup_entities()
        res_b = next(r for ch in before_st[0] if ch.name == chain
                     for r in ch if r.seqid.num == resno)
        fit_b = _fit(res_b, m)
        z_b = _bond_z(res_b, rt)

        run = refine_one(pdb_cur, pdb_out, maps, chain, resno,
                         weight=weight, exe=exe, timeout=timeout,
                         dictin=dictin)
        if not run.get("ran"):
            copies.append({"chain": chain, "resno": resno,
                           "verdict": "could_not_run", **run})
            continue

        after_st = gemmi.read_structure(str(pdb_out))
        after_st.setup_entities()
        res_a = next(r for ch in after_st[0] if ch.name == chain
                     for r in ch if r.seqid.num == resno)
        fit_a = _fit(res_a, m)
        z_a = _bond_z(res_a, rt)

        loss, at_key, n_shared = _worst_loss(fit_b.get("per_atom", {}),
                                             fit_a.get("per_atom", {}))
        shift = max((res_b[j].pos.dist(res_a[j].pos)
                     for j in range(min(len(res_b), len(res_a)))),
                    default=0.0)
        crossed = [(n1, n2) for (z, n1, n2) in z_a
                   if abs(z) > GEOMETRY_BAR_Z
                   and not any(abs(zb) > GEOMETRY_BAR_Z and (nb1, nb2) == (n1, n2)
                               for (zb, nb1, nb2) in z_b)]

        reasons = []
        if loss is not None and loss > MAX_ATOM_LOSS_SIGMA:
            reasons.append(f"{at_key[0]} lost {loss:.2f} sigma, past "
                           f"{MAX_ATOM_LOSS_SIGMA}")
        if crossed:
            reasons.append(f"{len(crossed)} bond(s) crossed |Z| "
                           f"{GEOMETRY_BAR_Z}: {crossed[:3]}")
        if shift > MAX_SHIFT_A:
            reasons.append(f"an atom moved {shift:.2f} A, past "
                           f"{MAX_SHIFT_A}")

        rmsz_b = (sum(z*z for z, _, _ in z_b) / len(z_b)) ** 0.5 if z_b else None
        rmsz_a = (sum(z*z for z, _, _ in z_a) / len(z_a)) ** 0.5 if z_a else None
        copies.append({
            "chain": chain, "resno": resno,
            "verdict": "refused_locally" if reasons else "passed_local_arms",
            "refused_because": reasons,
            "objective_only_mean_2fofc": {
                "before": round(fit_b.get("mean", 0.0), 3),
                "after": round(fit_a.get("mean", 0.0), 3)},
            "worst_atom_loss_sigma": (round(loss, 3) if loss is not None else None),
            "worst_atom": at_key[0] if at_key else None,
            "atoms_compared": n_shared,
            "max_shift_a": round(shift, 3),
            "bond_rmsz": {"before": (round(rmsz_b, 2) if rmsz_b else None),
                          "after": (round(rmsz_a, 2) if rmsz_a else None)},
            "bonds_crossing_the_bar": crossed,
            "pdb": str(pdb_out),
        })
        if reasons:
            refused += 1
        else:
            pdb_cur = pdb_out          # accepted copies accumulate

    # The clashscore arm. Absent values leave the whole run undecided.
    if clashscore_before is None or clashscore_after is None:
        verdict = "undecided"
        why = ("the clashscore arm was not supplied, and it is the only "
               "arm this refit does not optimise. Nothing is accepted on "
               "the density numbers alone: they are the optimiser's own "
               "objective")
        rise = None
    else:
        rise = clashscore_after - clashscore_before
        if rise > MAX_CLASHSCORE_RISE:
            verdict = "refused"
            why = (f"MolProbity's clashscore rose {rise:+.2f}, past "
                   f"{MAX_CLASHSCORE_RISE}. The refit traded contacts for "
                   f"density, which is refused however much the density "
                   f"improved")
        elif refused:
            verdict = "partially_refused"
            why = f"{refused} of {len(targets)} copy(ies) failed a local arm"
        else:
            verdict = "accepted"
            why = (f"every local arm held and the clashscore moved "
                   f"{rise:+.2f}, inside {MAX_CLASHSCORE_RISE}")

    return {
        "component": comp, "dictionary": dictin,
        "preparation": prep,
        "copies": copies,
        "n_copies": len(targets),
        "n_refused_locally": refused,
        "clashscore": {"before": clashscore_before, "after": clashscore_after,
                       "rise": (round(rise, 3) if rise is not None else None),
                       "bar": MAX_CLASHSCORE_RISE},
        "verdict": verdict,
        "why": why,
        "final_pdb": str(pdb_cur),
        "what_the_density_numbers_are":
            "the optimiser's own objective, reported so a reader can see "
            "what the refit did, and NOT evidence that it improved the "
            "model. A density-driven refit improving density fit says only "
            "that it ran.",
        "what_this_does_not_check":
            "anything about the waters and other components dropped before "
            "the run, counted in preparation; whether the refitted "
            "conformation is the chemically correct one; and the archive's "
            "own verdict, which needs a new validation report.",
    }
