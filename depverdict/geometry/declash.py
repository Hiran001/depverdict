# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Resolve a close contact, where the data licenses a move and only there.

Every geometry correction in this package can raise the MolProbity
clashscore. This module supplies a move that can lower it again, so that
an iterative fixer that corrects an angle and raises the clashscore has a
way to respond.

It is not a clashscore reducer. A contact is often an accurate
description of a difficult region, and moving atoms to clear one is then
cosmetic: the structure validates better while modelling order that was
not observed. On one structure, `24` contacts sorted into `10` whose
separation is below the map's resolution, `5` describing genuine
disorder, `5` whose atoms could not be located, and `4` the data can
speak to. **It acts on the fourth group and declines the rest with the
reason.**

The evidence decides. `diagnose.flag_evidence.decide_flag` classifies a
flag against the map, and this module calls it rather than holding a
second rule. A contact it does not call `actionable` is not acted on.

The heavy parent is what is judged. MolProbity adds riding hydrogens to
find contacts and a deposited model carries none, so asking the map
about the hydrogen returns nothing. The heavy atom it rides on is in
the file and is what carries density.

What selects the move is not what judges it. The move is chosen by the
density at the moved atoms, which is what the underlying refit
optimises, so that density does not judge the result. The verdict comes
from MolProbity's clashscore and rotamer per cent, which take no part in
choosing the move and do not see the quantity the refit used. A write
is kept only where the targeted contact shrinks and neither of those
gets worse.
"""
from __future__ import annotations

import pathlib

import gemmi

from ..diagnose.flag_evidence import decide_flag
from ..validate import molprobity as _mp
from . import fix as _fix
from . import real_space as _rs

#: A contact must shrink by at least this to count as relieved. Below it
#: the pair has moved without the overlap meaningfully changing, and
#: MolProbity prints overlaps to 0.001.
MIN_RELIEF = 0.05

#: Atoms that belong to the backbone. A contact whose weak side is one
#: of these is not reachable by a side-chain refit, so it is declined
#: with that reason rather than answered by refitting a side chain that
#: is not the cause.
BACKBONE = {"N", "CA", "C", "O", "OXT"}


def _residue(st, chain_name: str, seqid: int, model_index: int = 0):
    for ch in st[model_index]:
        if ch.name != chain_name:
            continue
        for res in ch:
            if res.seqid.num == seqid:
                return ch, res
    return None, None


def _as_maps(maps, st):
    """A loaded, frame-checked `Maps`, whatever the caller passed.

    The driver supplies a path, and every density consumer here needs a
    `Maps` object. The conversion is made in this one function, which
    both `plan` and `resolve` call, so that neither passes a path on to
    a consumer.

    The frame is checked here as well: `Maps` refuses to sample until
    the map has been matched to a model.

    An already-loaded object is returned unchanged, so a caller that
    holds one does not read the file twice and does not repeat the
    frame comparison.
    """
    if isinstance(maps, (str, pathlib.Path)):
        from ..diagnose import density as _D
        m = _D.Maps(str(maps))
        m.assert_matches_model(st)
        return m
    return maps


def plan(model: str, maps, *, mean_b: float | None = None,
         molprobity_copy: dict | None = None) -> dict:
    """Classify every contact and say which ones a move is licensed for.

    No model is written. The decision is kept separate from the refit,
    so that it can be read and recorded before anything moves.
    `molprobity_copy` is the MolProbity copy whose contact list is read,
    as `validate.molprobity.select` returns it; without one `select()`
    chooses.
    """
    pairs = _mp.clash_pairs(model, copy=molprobity_copy)
    if pairs.get("state") != "MEASURED":
        return {"state": "NOT MEASURED", "why": pairs.get("why"),
                "contacts": []}

    st = gemmi.read_structure(model)
    st.setup_entities()
    if mean_b is None:
        bs = [a.b_iso for ch in st[0] for r in ch for a in r]
        mean_b = sum(bs) / len(bs) if bs else None

    _maps = _as_maps(maps, st)

    out = []
    for p in pairs["pairs"]:
        q = _mp.resolve_parents(p, st)
        judged = dict(q)
        if all(x is not None for x in q["parents_at"]):
            judged["atoms_at"] = q["parents_at"]
        try:
            if any(p.get("icodes") or ()):
                # The evidence reads a residue by chain and number, which
                # at an insertion code is the residue without the code.
                raise ValueError(
                    "an atom of this contact carries an insertion code, "
                    "and the evidence is read by chain and residue number")
            d = decide_flag(judged, st, _maps, mean_b=mean_b)
        except Exception as exc:                              # noqa: BLE001
            d = {"state": "not_assessed",
                 "reason": f"{type(exc).__name__}: {exc}"}

        row = {"overlap": p["overlap"], "residues": p["residues"],
               "atoms_at": p["atoms_at"],
               "parents_at": q["parents_at"],
               "state": d.get("state"), "reason": d.get("reason"),
               "act": False, "decline_because": ""}

        if d.get("state") != "actionable":
            row["decline_because"] = (
                f"the evidence state is {d.get('state')!r}, not "
                f"'actionable'. {d.get('reason') or ''}")
            out.append(row)
            continue

        # Which side moves. `decide_flag` names, in its reason, the
        # atom the map does not support, and that atom is the one with a
        # reason to move. Moving the well-supported side would move an
        # atom the data places.
        weak = None
        reason = d.get("reason") or ""
        for side in q["parents_at"]:
            if side and side[2] and side[2] in reason.split():
                weak = side
                break
        if weak is None:
            for side in q["parents_at"]:
                if side and side[2] and reason.startswith(side[2]):
                    weak = side
                    break
        if weak is None:
            row["decline_because"] = (
                "the judge's reason does not name which atom is weak, so "
                "the side to move could not be identified. Moving the "
                "wrong side would move the atom the data places.")
            out.append(row)
            continue

        if weak[2] in BACKBONE:
            row["decline_because"] = (
                f"the weakly supported atom {weak[2]} is backbone. A "
                f"side-chain refit cannot move it, and refitting the "
                f"side chain instead would change an atom that is not "
                f"the problem.")
            row["weak_side"] = list(weak)
            out.append(row)
            continue

        row["act"] = True
        row["weak_side"] = list(weak)
        out.append(row)

    acts = [r for r in out if r["act"]]
    return {
        "state": "MEASURED",
        "contacts": out,
        "n_contacts": len(out),
        "n_actionable": sum(1 for r in out if r["state"] == "actionable"),
        "n_to_act": len(acts),
        "residues_to_act": sorted({tuple(r["weak_side"][:2])
                                   for r in acts if r.get("weak_side")}),
        "what_this_is": (
            "a classification of every contact against the map, and the "
            "subset a move is licensed for. A contact that is not acted "
            "on is not a failure to fix: it is one the data cannot "
            "license a move for, and each carries its reason."),
    }


def resolve(model: str, maps, out_path: str, *,
            mean_b: float | None = None,
            molprobity_timeout: int = 1800,
            molprobity_copy: dict | None = None) -> dict:
    """Refit the side chains a move is licensed for, and judge the result.

    One refit is made per residue the plan names, not per contact. Two
    contacts on one side chain are one problem, and a second refit
    would be fitted against a model the first had already moved.

    The judge does not choose the move. `real_space.refine_residue`
    chooses by the density at the moved atoms, so that density does not
    judge it. The verdict is MolProbity's clashscore and rotamer per
    cent, which the refit does not optimise, together with the targeted
    contacts themselves.

    The write is refused unless all three hold: every targeted contact
    shrinks by at least `MIN_RELIEF`, the clashscore does not rise by
    more than `molprobity.TOLERANCE`, and neither does the rotamer per
    cent. A clashscore or rotamer per cent that could not be measured
    is a refusal as well. A targeted contact is matched by its pair of
    residues and compared with the smallest overlap that pair still
    shows, and a pair absent from the contact list of the refitted
    model counts as relieved. A refit that clears its target while
    making the structure worse elsewhere is thereby kept out.

    The model is written from the parsed structure, so the output
    carries the categories the structure holds rather than every
    category of the input document. It is written to a staged name
    beside `out_path` and moved there only when nothing refuses it.

    `molprobity_copy` is the MolProbity copy every measurement here runs:
    the plan's contact list, both scores and the contact list of the
    refitted model. Inside the loop it is the copy the cycle's judge
    selected, so the gate and the judge measure with one copy. Without
    one, each measurement selects as `validate.molprobity.select()` does.
    The record names it under `molprobity_copy`.
    """
    p = plan(model, maps, mean_b=mean_b, molprobity_copy=molprobity_copy)
    if p.get("state") != "MEASURED":
        return {"state": "NOT MEASURED", "why": p.get("why"),
                "written": False}
    targets = [r for r in p["contacts"] if r.get("act")]
    if not targets:
        return {"state": "NOTHING LICENSED", "plan": p, "written": False,
                "why": ("no contact's evidence licenses a move. Each "
                        "carries its own reason in the plan; none is a "
                        "failure to fix.")}

    before = _mp.measure(model, timeout=molprobity_timeout,
                         copy=molprobity_copy)
    st = gemmi.read_structure(model)
    st.setup_entities()

    # The refit's own copy, frame-checked against the structure it will
    # move. `plan` above loaded one against its own read of the model.
    # This half reads the model again, so the frame comparison is made
    # against this object rather than carried over from the other.
    _rmaps = _as_maps(maps, st)

    # The restraints come from the package's own library loader, per
    # residue name. The refit needs each component's restraints, which
    # an empty `gemmi.MonLib` does not hold.
    from ..geometry import library as _lib
    try:
        _L = _lib.restraints({r.name for ch in st[0] for r in ch})
    except Exception as exc:                                  # noqa: BLE001
        return {"state": "NOT MEASURED", "plan": p, "written": False,
                "why": (f"the restraint library could not be loaded "
                        f"({exc}), so no refit was attempted. This is "
                        f"not a pass.")}

    refits, failed = [], []
    for ch_name, seqid in p["residues_to_act"]:
        ch, res = _residue(st, ch_name, seqid)
        if res is None:
            failed.append(f"{ch_name}/{seqid} is not in the model")
            continue
        try:
            comp = _L.get(res.name)
            if comp is None:
                failed.append(f"{ch_name}/{seqid}: the library has no "
                              f"component {res.name!r}, so its "
                              f"restraints are unknown and no refit was "
                              f"attempted")
                continue
            r = _rs.refine_residue(st, res, comp.rt, _rmaps,
                                   chain_name=ch_name, seqid=seqid)
            # `refine_residue` measures each candidate and restores the
            # residue before it returns, so its record is a proposal.
            # The chosen torsions are applied here, which is what puts
            # the refit into the model this operation writes.
            if r.get("applied"):
                got = _fix.op_rotamer(
                    st, res, comp.rt,
                    {"chain": ch_name, "seqid": seqid,
                     "chis": list(r["refined_chis"])})
                if "applied" not in got:
                    r = dict(r)
                    r.pop("applied", None)
                    r["declined"] = (
                        f"the conformation the search chose could "
                        f"not be applied: {got.get('declined')}")
        except Exception as exc:                              # noqa: BLE001
            failed.append(f"{ch_name}/{seqid}: "
                          f"{type(exc).__name__}: {exc}")
            continue
        # `refine_residue` returns the gain as `gain_sigma` and puts its
        # explanatory sentence under `declined`, which is set only when
        # the refit was declined.
        refits.append({"residue": f"{ch_name}/{seqid}",
                       "accepted": not r.get("declined"),
                       "why_declined": r.get("declined"),
                       "gain_sigma": r.get("gain_sigma"),
                       "weakest_before_sigma": r.get("base_weak_sigma"),
                       "weakest_after_sigma": r.get("final_weak_sigma")})

    if not any(x["accepted"] for x in refits):
        return {"state": "NO REFIT ACCEPTED", "plan": p, "refits": refits,
                "failed": failed, "written": False,
                "why": ("every refit was declined by its own density "
                        "test, so nothing was written.")}

    # The model is staged, judged, and then promoted. The three arms
    # below need a file to measure, and on a refusal this record reports
    # `out: None` and `written: False`, a positive statement that no
    # model is at that path. The staged file is therefore removed on a
    # refusal and on a raise out of either measurement. The staging
    # name is the one the sibling writers use, `.candidate.` before the
    # destination name: a leading dot keeps it out of a glob for the
    # output, and the extension is kept because the staged file is read
    # back by programs that decide format from it.
    import pathlib as _pl
    _dest = _pl.Path(out_path)
    _staged = _dest.with_name(".candidate." + _dest.name)
    st.make_mmcif_document().write_file(str(_staged))
    try:
        after = _mp.measure(str(_staged), timeout=molprobity_timeout,
                            copy=molprobity_copy)
        pairs_after = _mp.clash_pairs(str(_staged), copy=molprobity_copy)
    except BaseException:
        _staged.unlink(missing_ok=True)
        raise

    # Whether the targeted contacts shrank. A count over a threshold
    # would hide a pair that moved partway, so each targeted pair is
    # matched by its residues and its overlap compared.
    def key(row):
        return tuple(sorted(row["residues"]))
    after_by = {}
    for q in (pairs_after.get("pairs") or []):
        after_by.setdefault(key(q), []).append(q["overlap"])
    relief = []
    for t in targets:
        was = t["overlap"]
        now = min(after_by.get(key(t), [0.0]), default=0.0)
        relief.append({"residues": t["residues"], "before": was,
                       "after": now, "relieved": (was - now) >= MIN_RELIEF})

    reasons = []
    if not all(r["relieved"] for r in relief):
        reasons.append(
            "a targeted contact did not shrink by "
            f"{MIN_RELIEF}: "
            + "; ".join(f"{' / '.join(r['residues'])} {r['before']:.3f} "
                        f"to {r['after']:.3f}"
                        for r in relief if not r["relieved"]))
    for k, label in (("clashscore", "clashscore"),
                     ("rotamer_outlier_percent", "rotamer outliers")):
        b, a = (before or {}).get(k), (after or {}).get(k)
        if b is None or a is None:
            reasons.append(f"{label} NOT MEASURED, so not shown unharmed")
        elif a - b > _mp.TOLERANCE:
            reasons.append(f"{label} rose, {b} to {a}")

    if reasons:
        _staged.unlink(missing_ok=True)
    else:
        _staged.replace(_dest)

    return {
        "state": "WRITTEN" if not reasons else "REFUSED",
        "written": not reasons,
        "out": out_path if not reasons else None,
        "plan": p, "refits": refits, "failed": failed,
        "relief": relief,
        "molprobity_before": before, "molprobity_after": after,
        "molprobity_copy": (
            _mp.copy_record(molprobity_copy) if molprobity_copy else
            "none was passed, so each measurement selected its own as "
            "depverdict.validate.molprobity.select() does; each measurement "
            "above names the copy that made it"),
        "refusals": reasons,
        "what_judged_this": (
            "MolProbity's clashscore and rotamer per cent, which the "
            "refit does not optimise and cannot see, together with the "
            "targeted contacts themselves. The density the refit chose "
            "by is deliberately NOT part of the verdict."),
    }
