#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Real-space refinement of a side chain: a continuous fit to the density.

`density_fit` chooses among the conformations a rotamer library lists, so
its accuracy is bounded by the library's spacing: on the recovery control
it lands on the nearest mode, `19.5` degrees from the conformation it is
asked to find. A refined side chain sits between modes, because a
refinement puts it where the density is. This module searches that space.

The method is the one a person drives by hand in Coot. Torsion angles are
the only degrees of freedom, so every bond length and bond angle is
preserved by the arithmetic. Writing the result is the only step that
perturbs one: an mmCIF carries coordinates to three decimals, so a
rotated atom lands on that grid. Measured over every bonded pair of one
structure's refits, the largest change is 0.000882 A and the median
0.000223, and no restraint crossed |Z| 4 or 5 in either direction. Geometry is
therefore preserved to the file's own precision, with no restraint
changing status. Within that space the density at the moved atoms is
maximised by coordinate descent: each torsion in turn is scanned over a
window, the best position is taken, and the sweep repeats until no
torsion improves by more than a stated amount.

The quantity maximised is the sum of 2mFo-DFc over the side-chain heavy
atoms, which is what a real-space target is. The weakest atom is reported
beside it and is what acceptance is decided on, because a conformation is
only as well placed as its worst atom and a sum can be carried by a
well-ordered base while the tip sits in noise.

Torsions are refined, not coordinates: a bond length that is wrong stays
wrong, and an atom cannot move off the arc its torsions describe. A full
real-space refinement relaxes every coordinate against a restraint
target and can reach a fit this search cannot. This search preserves
covalent geometry by construction, so its result cannot introduce a bond
or angle outlier.

Hydrogens are carried but not scored. They move with the fragment, so a
clash measure sees them where they will be; the density target reads
heavy atoms, because a riding hydrogen's position is a construction and
not an observation.

The clash condition is the one a torsion search needs, which differs in
two respects from the one a bond or angle correction needs:

  * Contacts inside the moved residue are reported. `fix._overlaps`
    excludes them by default, because a bond or angle correction moves an
    atom a fraction of an Angstrom against the restraints that hold a
    residue's own internal distances. Turning chi2 can swing a side-chain
    atom onto its own backbone, so the exclusion is switched off here.
    Pairs closer than `fix.WITHIN_RESIDUE_MIN_BONDS` bonds in the
    component's bond graph stay excluded, since no torsion changes them;
    the measured basis of that exclusion is written beside the constant.

  * The comparison is per pair and not of maxima. A comparison of the
    worst overlap before and after accepts an operation that relieves one
    deep contact and creates a different shallower one.
    `fix.clash_verdict` is the comparison, shared with the geometry route
    so there is one definition of it.

The search consults no rotamer evaluator, so it can stop between rotamer
wells. `apply_fits` therefore judges the written model with MolProbity,
unless the caller declares an ungated write, and keeps it only where
neither the clashscore nor the rotamer-outlier percentage rose.
"""
from __future__ import annotations

import gemmi

from . import fix as _fix
from . import rotamer_lib
from ..diagnose import density as D

#: The window each torsion is scanned over, in degrees either side of its
#: current value, and the step. A window wider than the spacing between
#: rotamer modes lets a sweep cross from one well to a neighbouring one;
#: a step finer than the map's own resolution would be fitting noise.
WINDOW_DEG = 60.0
STEP_DEG = 3.0

#: A sweep that improves the target by less than this is the last one.
CONVERGED = 0.01

#: And a hard cap, so a pathological case terminates rather than sweeping
#: until something else stops it.
MAX_SWEEPS = 8

#: The gain in the weakest side-chain atom required before a refined
#: conformation is taken, matching `density_fit` so the two operations
#: cannot disagree about what counts as an improvement.
MIN_GAIN_SIGMA = 0.30

CLASH = _fix.CLASH


def _heavy_sidechain(res):
    """Side-chain heavy atoms: what the target is summed over."""
    skip = {"N", "CA", "C", "O", "OXT"}
    return [a for a in res
            if a.element != gemmi.Element("H")
            and a.name.strip() not in skip]


def _score(res, maps, altloc: str = ""):
    """(sum, weakest, weakest atom) of 2mFo-DFc over the side chain.

    None for all three where the density could not be read, which is a
    missing measurement and never a score of zero: a conformation whose
    density is unreadable would otherwise beat one that is merely weak.
    """
    s = D.sidechain_support(res, maps)
    confs = s["conformers"]
    key = (altloc or "").strip().upper()
    conf = confs.get(key)
    if conf is None and not key and len(confs) == 1:
        conf = next(iter(confs.values()))
    if conf is None:
        return None, None, None
    vals = [(a.get("map_2fofc_sigma"), a.get("atom"))
            for a in conf.get("atoms", [])
            if a.get("map_2fofc_sigma") is not None]
    if not vals:
        return None, None, None
    weakest, name = min(vals, key=lambda t: t[0])
    return sum(v for v, _ in vals), weakest, name


def _snapshot(res):
    return [gemmi.Position(a.pos.x, a.pos.y, a.pos.z) for a in res]


def _restore(res, snap):
    for a, p in zip(res, snap):
        a.pos = gemmi.Position(p.x, p.y, p.z)


def refine_residue(st, res, rt, maps, *, chain_name: str, seqid: int,
                   altloc: str = "", window: float = WINDOW_DEG,
                   step: float = STEP_DEG,
                   min_gain: float = MIN_GAIN_SIGMA,
                   max_sweeps: int = MAX_SWEEPS) -> dict:
    """Maximise the density at this side chain over its torsions.

    Returns a record whose every branch names what was measured. A
    decline carries the figure that refused it.
    """
    comp = res.name.strip().upper()
    n = rotamer_lib.n_chi(comp)
    if not n:
        return {"declined": f"{comp} has no side-chain torsion, so there "
                            f"is nothing to refine", "comp": comp}
    start = rotamer_lib.chis(res, altloc)
    if start is None or any(x is None for x in start[:n]):
        return {"declined": f"{comp} does not carry every atom its "
                            f"torsions need", "comp": comp}
    start = [float(x) for x in start[:n]]

    base_sum, base_weak, base_atom = _score(res, maps, altloc)
    if base_sum is None:
        return {"declined": "the density of the conformation the model "
                            "holds could not be read, so there is "
                            "nothing to improve on", "comp": comp}

    snap = _snapshot(res)
    # The contact map is built with the residue's own interior visible.
    # See the module docstring: a torsion search needs the whole-residue
    # exclusion switched off.
    sep = _fix.bond_separations(rt)

    def overlaps_now():
        return _fix._overlaps(st, list(res), res, ns=None,
                              chain_name=chain_name,
                              within_residue=True, bond_separation=sep)

    before_overlap = overlaps_now()
    worst_before = max(before_overlap.values(), default=0.0)

    def try_chis(target):
        """(sum, weakest, contact map) for a candidate, or None.

        The contact map and not its maximum: acceptance compares pair by
        pair, so a maximum that falls while a new contact appears cannot
        hide one.
        """
        r = _fix.op_rotamer(st, res, rt,
                            {"chain": chain_name, "seqid": seqid,
                             "altloc": altloc, "chis": list(target)})
        if "applied" not in r:
            _restore(res, snap)
            return None
        tot, weak, _nm = _score(res, maps, altloc)
        after = overlaps_now()
        _restore(res, snap)
        if tot is None:
            return None
        return tot, weak, after

    cur = list(start)
    got = try_chis(cur)
    if got is None:
        return {"declined": "the conformation the model holds could not "
                            "be reapplied by the torsion operation, so "
                            "the search has no starting point",
                "comp": comp}
    best_sum, best_weak, _after0 = got
    sweeps, evaluated = [], 1

    for sweep in range(max_sweeps):
        gained = 0.0
        for i in range(n):
            local_best = (best_sum, cur[i])
            k = int(window / step)
            for j in range(-k, k + 1):
                if j == 0:
                    continue
                cand = list(cur)
                cand[i] = (cur[i] + j * step) % 360.0
                r = try_chis(cand)
                evaluated += 1
                if r is None:
                    continue
                tot, weak, after = r
                # A candidate that clashes is not scored, whatever its
                # density: a side chain pushed into a neighbour has
                # density because the neighbour is there.
                #
                # The comparison is pair by pair, through
                # `fix.clash_verdict`, so that there is one definition of
                # it. A comparison of maxima would accept a candidate
                # that removes one deep contact and creates a different
                # shallower one.
                if _fix.clash_verdict(before_overlap, after)["worsened"]:
                    continue
                if tot > local_best[0]:
                    local_best = (tot, cand[i])
            if local_best[0] > best_sum:
                gained += local_best[0] - best_sum
                best_sum = local_best[0]
                cur[i] = local_best[1]
        sweeps.append({"sweep": sweep + 1,
                       "chis": [round(x, 1) for x in cur],
                       "sum_sigma": round(best_sum, 3),
                       "gain": round(gained, 4)})
        if gained <= CONVERGED:
            break

    final = try_chis(cur)
    if final is None:
        return {"declined": "the refined conformation could not be "
                            "re-applied, so nothing is proposed",
                "comp": comp}
    fin_sum, fin_weak, fin_after = final
    fin_worst = max(fin_after.values(), default=0.0)
    verdict = _fix.clash_verdict(before_overlap, fin_after)

    moved = max(min(abs(a - b) % 360.0, 360.0 - abs(a - b) % 360.0)
                for a, b in zip(cur, start))
    rec = {"comp": comp, "chain": chain_name, "seqid": seqid,
           "altloc": altloc, "n_chi": n,
           "window_deg": window, "step_deg": step,
           "sweeps": sweeps, "conformations_evaluated": evaluated,
           "start_chis": [round(x, 1) for x in start],
           "refined_chis": [round(x, 1) for x in cur],
           "largest_torsion_change_deg": round(moved, 1),
           "sum_sigma_before": round(base_sum, 3),
           "sum_sigma_after": round(fin_sum, 3),
           "weakest_before": round(base_weak, 3),
           "weakest_before_atom": base_atom,
           "weakest_after": round(fin_weak, 3),
           "worst_overlap_before": round(worst_before, 3),
           "worst_overlap_after": round(fin_worst, 3),
           "contacts_measured_before": len(before_overlap),
           "contacts_measured_after": len(fin_after),
           "within_residue_contacts_reported": True,
           "within_residue_min_bonds": _fix.WITHIN_RESIDUE_MIN_BONDS,
           "clash_pairs_worsened": verdict["clash_pairs"],
           "would_decline_on_the_worst_overlap_alone":
               verdict["would_decline_on_the_worst_overlap_alone"]}
    gain = fin_weak - base_weak
    rec["gain_sigma"] = round(gain, 3)
    # The two values the gain is a difference of, recorded as fields so
    # that a caller does not have to parse them out of the decline
    # sentence.
    rec["weakest_before_sigma"] = round(base_weak, 3)
    rec["weakest_after_sigma"] = round(fin_weak, 3)
    # The conformation that is written is the one that is checked. Each
    # candidate is tested individually on the same comparison, but a
    # sweep composes one choice per torsion and the composite is what a
    # caller applies, so the composite is tested on its own.
    if verdict["worsened"]:
        rec["declined"] = (
            f"the refined conformation creates or deepens "
            f"{len(verdict['worsened'])} contact(s) past the {CLASH} A at "
            f"which a contact is a clash: "
            f"{'; '.join(verdict['worsened'][:4])}. Contacts inside the "
            f"residue are included, at "
            f"{_fix.WITHIN_RESIDUE_MIN_BONDS} bonds of separation or "
            f"more, because a torsion is exactly what swings a side-chain "
            f"atom onto its own backbone.")
        return rec
    if gain < min_gain:
        rec["declined"] = (
            f"the refined conformation puts the weakest side-chain atom "
            f"at {fin_weak:.3f} sigma against {base_weak:.3f} for the "
            f"one the model holds, a gain of {gain:+.3f}, under the "
            f"{min_gain} this requires. The sum over the side chain rose "
            f"{base_sum:.3f} to {fin_sum:.3f}, so the search did move "
            f"toward density; it did not move the WEAKEST atom enough "
            f"for this to be distinguishable.")
        return rec
    rec["applied"] = True
    rec["chis"] = rec["refined_chis"]
    rec["because"] = (
        f"the weakest side-chain atom rises from {base_weak:.3f} to "
        f"{fin_weak:.3f} sigma, a gain of {gain:+.3f}, with the sum over "
        f"the side chain rising {base_sum:.3f} to {fin_sum:.3f}, on a "
        f"conformation reached by rotating torsions only, and with no "
        f"contact pair created or deepened past {CLASH} A, counting the "
        f"{len(fin_after)} contact(s) on this side chain including the "
        f"ones inside the residue itself")
    return rec


def apply_fits(model: str, maps: str, out_dir: str, *,
               targets=None, min_gain: float = MIN_GAIN_SIGMA,
               guard=None, molprobity_gate: bool = True,
               require_molprobity: bool = False,
               molprobity_copy: dict | None = None) -> dict:
    """Refit every targeted side chain and write the result.

    The same measurement `refine_residue` reports, applied. A residue is
    moved only where its weakest side-chain atom gains at least
    `min_gain` sigma, which is the same bar the reporting form declines
    on, so the two cannot disagree about what is worth doing.

    The edit is written as row edits inside the document that was read,
    as the covalent route does: writing a model out through a parser
    drops mmCIF categories, and a deposition depends on the header they
    hold. Every moved atom must match exactly one row and a count that is
    not one raises.

    `targets` is a set of (chain, seqid). None means every residue in the
    model, which is a larger question and is recorded as
    `targets_given: False`. A residue with no side-chain torsion is then
    filed as skipped.

    The write is gated on MolProbity. The model is written to a staged
    name, `molprobity.clashscore` and `molprobity.rotalyze` are run on it
    and on the model it came from, and the staged file is promoted only
    where neither quantity rose by more than `molprobity.TOLERANCE`.
    MolProbity has no part in choosing which residue or torsion is tried,
    which the validation report and the density decide, but it does
    decide whether the result is kept. A later comparison of the same two
    quantities on the same pair of files therefore repeats this test and
    is not independent evidence. The gate is needed because a refit can
    improve every quantity it selects on and still raise both: on one
    structure, clashscore by `1.84` and rotamer outliers by `0.82`
    percentage points. The local comparison shows such a rise
    before a validation report is requested.

    `molprobity_gate=False` declares an ungated write: the write then
    proceeds and the record says `verdict: NOT_RUN` with the reason, so a
    consumer can refuse it. The gate is on by default.

    `molprobity_copy` is the MolProbity copy the gate runs. Inside the
    loop it is the copy the cycle's judge selected; without one the gate
    selects as `validate.molprobity.select()` does. The verdict names it.

    `require_molprobity=True` turns an absent toolchain into a raise
    instead of a `COULD_NOT_RUN` verdict. Without it, a machine with no
    CCP4 gets that verdict: no model is written, and the record states
    that nothing was measured, which is not a pass.
    """
    import json
    import pathlib as _pl

    import gemmi

    from ..diagnose import density as _D
    from ..safety import ReadOnlyGuard, safe_destination
    from ..validate import molprobity as _mp
    from . import library as _lib
    from .fix import _write_positions_into_document

    # The target set is normalised once, here. A decision is serialised
    # into the log, so the branch that names targets writes them as a
    # list of [chain, seqid] lists, which is neither equal to the
    # (chain, seqid) tuple tested below nor hashable.
    if targets is not None:
        _norm = set()
        for _t in targets:
            if not isinstance(_t, (list, tuple)) or len(_t) != 2:
                raise ValueError(
                    f"a target must be a (chain, seqid) pair and "
                    f"{_t!r} is not one. Nothing was written.")
            _norm.add((str(_t[0]), int(_t[1])))
        targets = _norm
    guard = guard or ReadOnlyGuard()
    m = guard.register(model)
    guard.register(maps)
    out = guard.assert_outside_inputs(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    doc = gemmi.cif.read(str(m))
    block = next((b for b in doc if b.find_values("_atom_site.id")), None)
    if block is None:
        raise ValueError(f"{m} carries no _atom_site loop")
    cats_before = set(block.get_mmcif_category_names())

    st = gemmi.read_structure(str(m))
    st.setup_entities()
    st.setup_cell_images()
    maps_obj = _D.Maps(str(maps))
    # The map must be of this crystal or the operation does not run. The
    # sampler returns a number at every atom whatever crystal the
    # coefficients come from, so the frame is checked before any fit is
    # decided on it.
    maps_obj.assert_matches_model(st, model_path=str(model))
    L = _lib.restraints({r.name for ch in st[0] for r in ch})

    applied, declined, skipped, extra = [], [], [], []
    moved_keys = set()
    # Every target leaves a row, and the three lists are asserted to
    # partition the target set below. A target with no row would be
    # indistinguishable from a target never examined.
    seen_targets: set = set()

    def row(res, ch_name, kind, rec_):
        """File one outcome row and remember which target produced it."""
        key = (ch_name, res.seqid.num)
        rec_.setdefault("target", [ch_name, res.seqid.num])
        rec_.setdefault("comp", res.name.strip().upper())
        rec_.setdefault("outcome", kind)
        if key in seen_targets:
            # A second residue at one target, which an insertion code
            # makes possible. It is recorded in full rather than dropped,
            # and it is kept out of the three lists so that their counts
            # still close against the target set.
            rec_["note"] = (
                f"a second residue in chain {ch_name} carries sequence "
                f"number {res.seqid.num}, distinguished by its insertion "
                f"code. The target names the number only, so this row is "
                f"reported beside the first rather than in place of it.")
            extra.append(rec_)
            return
        seen_targets.add(key)
        {"applied": applied, "declined": declined,
         "skipped": skipped}[kind].append(rec_)

    for ch in st[0]:
        for res in ch:
            if targets is not None \
                    and (ch.name, res.seqid.num) not in targets:
                continue
            comp = L.get(res.name)
            if comp is None:
                # Recorded as a skip, with the reason. Without a library
                # component there is no bond graph, so neither the torsions
                # nor the contacts inside the residue can be read, and that
                # is a fact about this component rather than a verdict on
                # the residue.
                row(res, ch.name, "skipped", {
                    "skipped": f"{res.name.strip().upper()} is not defined "
                               f"by the restraint library in use, so it "
                               f"carries no torsion definition and no bond "
                               f"graph. Nothing was measured here."})
                continue
            before = [gemmi.Position(a.pos.x, a.pos.y, a.pos.z)
                      for a in res]
            r = refine_residue(st, res, comp.rt, maps_obj,
                               chain_name=ch.name, seqid=res.seqid.num,
                               min_gain=min_gain)
            if not r.get("applied"):
                # A decline with no density measurement still leaves a
                # row, filed as a skip. The two are kept apart because
                # they answer different questions: a decline says the map
                # was read and the conformation was not worth moving, a
                # skip says the measurement could not be made at all.
                if r.get("weakest_before") is not None:
                    row(res, ch.name, "declined", r)
                else:
                    r["skipped"] = r.pop("declined", "no reason recorded")
                    row(res, ch.name, "skipped", r)
                continue
            # Reapply the chosen conformation. `refine_residue` restores
            # the residue before returning, so the record it gives is a
            # proposal and the model is untouched until here.
            got = _fix.op_rotamer(
                st, res, comp.rt,
                {"chain": ch.name, "seqid": res.seqid.num,
                 "chis": list(r["refined_chis"])})
            if "applied" not in got:
                r["declined"] = (
                    f"the conformation this chose could not be "
                    f"re-applied when writing: {got.get('declined')}")
                r.pop("applied", None)
                row(res, ch.name, "declined", r)
                continue
            for k, a in enumerate(res):
                if a.pos.dist(before[k]) > 1e-9:
                    moved_keys.add((
                        (str(getattr(st[0], "num", 1) or 1), ch.name,
                         res.seqid.num,
                         (res.seqid.icode or "").strip(),
                         res.name.strip().upper(), a.name,
                         a.altloc if a.altloc not in ("", "\x00") else ""),
                        a))
            row(res, ch.name, "applied", r)

    # A target the model does not carry never reaches the loop, so its
    # skip is written here.
    if targets is not None:
        for key in sorted(set(targets) - seen_targets):
            skipped.append({
                "target": [key[0], key[1]], "comp": None,
                "outcome": "skipped",
                "skipped": f"no residue numbered {key[1]} was found in "
                           f"chain {key[0]} of this model, so the target "
                           f"names nothing here"})
            seen_targets.add(key)

    n_targets = len(set(targets)) if targets is not None else len(
        seen_targets)
    n_rows = len(applied) + len(declined) + len(skipped)
    # The counts close, or nothing is written. This is enforced rather
    # than printed, because a record whose rows do not account for its
    # targets cannot tell an unexamined target from one that was examined
    # and left no row.
    if n_rows != n_targets:
        raise RuntimeError(
            f"the record does not account for its targets: "
            f"{len(applied)} applied + {len(declined)} declined + "
            f"{len(skipped)} skipped = {n_rows}, against {n_targets} "
            f"target(s). Nothing was written. This is a bug in depverdict, "
            f"not in your file.")

    rec = {"model": str(m), "maps": str(maps),
           "targets_given": targets is not None,
           "targets": (sorted([c, int(i)] for c, i in set(targets))
                       if targets is not None else None),
           "n_targets": n_targets,
           "min_gain_sigma": min_gain,
           "window_deg": WINDOW_DEG, "step_deg": STEP_DEG,
           "within_residue_contacts_reported": True,
           "within_residue_min_bonds": _fix.WITHIN_RESIDUE_MIN_BONDS,
           "clash_comparison": "per contact pair, via fix.clash_verdict",
           "operations_applied": applied,
           "operations_declined": declined,
           "operations_skipped": skipped,
           "rows_at_a_duplicated_target": extra,
           "n_applied": len(applied),
           "n_declined": len(declined),
           "n_skipped": len(skipped),
           "molprobity_gate_requested": bool(molprobity_gate),
           "molprobity_required": bool(require_molprobity),
           "counts_close": True,
           "counts_close_means": (
               f"{len(applied)} + {len(declined)} + {len(skipped)} = "
               f"{n_rows} rows against {n_targets} target(s). Every "
               f"target carries exactly one row and the arithmetic was "
               f"asserted before this file was written."),
           "atoms_moved": len(moved_keys)}

    if not applied:
        rec["output"] = None
        rec["written"] = False
        # An empty answer is written. "No model was written so nothing
        # was compared" and "the models were compared and neither
        # quantity rose" are different states, and the record names which
        # one this is.
        rec["molprobity"] = {
            "verdict": "NOT_APPLICABLE",
            "why": ("no model was written, so there was no 'after' to "
                    "measure. Nothing was compared and nothing is "
                    "claimed about either quantity.")}
        rec["state"] = "no side chain gained enough to move"
        rec["what_this_is"] = (
            f"{len(declined)} side chain(s) were refitted and none gained "
            f"{min_gain} sigma on its weakest atom, so no model was "
            f"written. That is the bar working, not a failure. A further "
            f"{len(skipped)} target(s) were skipped and each carries its "
            f"reason in operations_skipped.")
        p = safe_destination(out, "real_space_edits.json", guard)
        p.write_text(json.dumps(rec, indent=1, default=str) + "\n")
        rec["record"] = str(p)
        return rec

    written = _write_positions_into_document(block, st, moved_keys)
    cats_after = set(block.get_mmcif_category_names())
    lost = sorted(cats_before - cats_after)
    if lost:
        raise RuntimeError(
            f"the edit would have dropped these mmCIF categories: "
            f"{', '.join(lost)}. Nothing was written. This is a bug in "
            f"depverdict, not in your file.")
    dest = safe_destination(out, _pl.Path(m).stem + "_real_space.cif",
                            guard)
    # The model is staged, judged, and only then promoted. The gate needs
    # a file to measure and the deliverable path never holds a model that
    # failed it, so the two are separated by a rename inside the same
    # directory. A staged file is removed on every exit that is not a
    # promotion, including an exception.
    #
    # The staged name is the one the covalent writer uses, `.candidate.`
    # before the destination name: a leading dot marks the file as not a
    # result and keeps it out of a glob for the output, and the `.cif`
    # extension is kept because the staged file is read back by a program
    # that decides format from it.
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
    # REFUSE and COULD_NOT_RUN both withhold the promotion.
    # `verdict_for_write` returns one of four values, and only ACCEPT
    # states that both quantities were measured on both models and
    # neither rose. COULD_NOT_RUN states that the programs were not
    # reachable, so nothing was measured and no model is promoted on it.
    # For scale, on a released entry the 11 refits this operation accepts
    # take the clashscore from 4.03 to 4.26 and the rotamer outliers from
    # 1.70 to 2.13 per cent, which the gate refuses. NOT_RUN promotes,
    # because that is the caller's declared ungated write and the record
    # says so.
    if verdict["verdict"] in (_mp.REFUSE, _mp.COULD_NOT_RUN):
        staged.unlink(missing_ok=True)
        rec["output"] = None
        rec["written"] = False
        rec["atom_rows_rewritten"] = written
        if verdict["verdict"] == _mp.REFUSE:
            rec["state"] = (
                f"THE WRITE WAS REFUSED. {len(applied)} side chain(s) "
                f"were refitted and the model that came out is worse by "
                f"MolProbity's own measure: {verdict['why']}. Nothing "
                f"was written. The operations are listed in "
                f"operations_applied and were applied in memory only.")
        else:
            rec["state"] = (
                f"THE WRITE WAS NOT MADE AND NOTHING WAS MEASURED. "
                f"{len(applied)} side chain(s) were refitted and the "
                f"gate that decides whether the result is kept could "
                f"not run: {verdict['why']} That is not a finding that "
                f"the refit is wrong, and it is not a pass. Pass "
                f"require_molprobity=True to raise here instead, or "
                f"molprobity_gate=False to declare an ungated write. "
                f"The operations are listed in operations_applied and "
                f"were applied in memory only.")
        rec["inputs_unchanged"] = guard.verify_unchanged()
        p = safe_destination(out, "real_space_edits.json", guard)
        p.write_text(json.dumps(rec, indent=1, default=str) + "\n")
        rec["record"] = str(p)
        return rec
    staged.replace(dest)
    rec.update({"output": str(dest), "written": True,
                "atom_rows_rewritten": written,
                "mmcif_categories_lost": lost,
                "inputs_unchanged": guard.verify_unchanged()})
    p = safe_destination(out, "real_space_edits.json", guard)
    p.write_text(json.dumps(rec, indent=1, default=str) + "\n")
    rec["record"] = str(p)
    return rec
