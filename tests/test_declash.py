#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The clash operation acts only where the data licenses a move.

A contact is often an accurate description of a difficult region, and
moving atoms to clear one reports a better-validating structure while
modelling order that was not observed. The controls here are therefore
mostly about what the operation refuses. On the structure it was
developed on, 24 contacts gave 4 actionable, 2 reachable, and 0 whose
density supports a move, so the refusal path is the one that runs
there.

The selector is not the judge. The refit chooses by density at the
moved atoms. The verdict comes from MolProbity's clashscore and rotamer
per cent, which the refit does not optimise and cannot see, together
with whether the targeted contacts shrank. An arm asserts that the
judge does not read the selector's quantity.

Exit 0 every control passed, 1 one or more failed, 2 could not run.
"""
from __future__ import annotations

import inspect
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    from depverdict.geometry import declash                      # noqa: E402
    from depverdict.orchestrate.catalogue import OPERATIONS       # noqa: E402
    from depverdict.orchestrate import state as _state            # noqa: E402
except Exception as exc:                                        # noqa: BLE001
    print(f"COULD NOT RUN: {type(exc).__name__}: {exc}")
    raise SystemExit(2)

results = []


def check(name: str, ok, detail: str = "") -> None:
    results.append((name, bool(ok), detail))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}"
          + (f": {detail}" if detail and not ok else ""))


def main() -> int:
    """Run every control. 0 all passed, 1 one or more failed."""
    # 1. It is reachable: the operation is in the catalogue a caller
    #    resolves it from.
    op = [o for o in OPERATIONS if o.id == "geometry.declash"]
    check("the operation is in the catalogue", bool(op), "absent")
    if not op:
        print("\n  0 of 1 control(s) passed")
        return 1
    op = op[0]

    # 2. A conformational claim, which decides which density condition
    #    applies: it asserts the atoms belong elsewhere, so the
    #    recipient site has to support it. A restraint claim would carry
    #    the weaker "do not make support worse" condition and would be
    #    the wrong rule for this operation.
    check("it claims a conformation, not a restraint",
          op.claim == "conformation", str(op.claim))

    # 3. It declares what it disturbs, including the clashscore it is
    #    built to lower: an operation that moves atoms can raise one
    #    elsewhere while lowering one here.
    check("it declares it disturbs the clashscore",
          "independent_quality.clashscore" in op.disturbs,
          str(op.disturbs))
    check("and the rotamer percent, because a refit changes rotamers",
          "independent_quality.rotamer_outlier_percent" in op.disturbs,
          str(op.disturbs))

    # 4. Its limits are declared. Each of these is a case the operation
    #    does not act on.
    cannot = " ".join(op.cannot).lower()
    for want, label in (("backbone", "it cannot move a backbone atom"),
                        ("resolution", "it cannot act below the map's "
                                       "resolution"),
                        ("disorder", "it cannot act on a contact "
                                     "describing disorder"),
                        ("hydrogen", "it cannot act on an atom the "
                                     "model does not carry")):
        check(label, want in cannot, f"not declared: {op.cannot}")

    # 5. Evidence is required, and its absence is not a pass.
    check("it requires evidence", op.evidence_required is True,
          str(op.evidence_required))
    check("and says what happens without it",
          "NOT MEASURED" in (op.evidence_without_it or ""),
          (op.evidence_without_it or "")[:80])

    # 6. The map has to match the model. A map from another model judges
    #    these coordinates against density they did not produce.
    keys = [p.path for p in op.preconditions]
    check("it requires the map to match the model",
          "maps.matches_model" in keys, str(keys))

    # 7. The selector is not the judge. The refit optimises density at
    #    the moved atoms, and the verdict does not read that quantity.
    src = inspect.getsource(declash.resolve)
    judged_on = ("clashscore" in src
                 and "rotamer_outlier_percent" in src)
    check("the verdict reads MolProbity, which the refit cannot see",
          judged_on, "the judge does not read MolProbity")
    optimised = {q.split(" ")[0] for q in
                 getattr(_state, "OPTIMISED_QUANTITIES", ())}
    leaked = sorted(q for q in optimised
                    if q and q in (op.reads or ()) and q in (op.disturbs or ()))
    check("it does not judge itself on a quantity it optimises",
          not leaked, f"reads and disturbs an optimised quantity: {leaked}")

    # 8. The targeted contact has to shrink. Otherwise a refit could
    #    satisfy every global statistic while leaving the contact it was
    #    called for untouched.
    check("a relief threshold is declared",
          getattr(declash, "MIN_RELIEF", None) is not None,
          "MIN_RELIEF is absent")
    check("and the result is refused when a target does not shrink",
          "did not shrink" in src, "no such refusal in resolve()")

    # 8b. The bar decides, in both directions. The presence of a name
    #     and of a substring is satisfied by any value of MIN_RELIEF, so
    #     the verdict is driven through resolve() itself with everything
    #     it consults replaced by a stated value, and the only quantity
    #     deciding the outcome is the relief. One targeted pair at a
    #     0.600 overlap: shrinking it to 0.580 is 0.020 and is REFUSED,
    #     shrinking it to 0.100 is 0.500 and is WRITTEN. MolProbity
    #     prints overlaps to 0.001 and calls a contact a clash at a
    #     0.400 overlap, so a usable bar lies between those two values.
    #     The arms bracket it: a bar at or below 0.020 fails the first
    #     and a bar above 0.500 fails the second.
    import tempfile
    import gemmi
    from depverdict.geometry import library as _lib
    from depverdict.geometry import real_space as _rs
    from depverdict.validate import molprobity as _mp

    _pair = ["A/10 ASP", "A/20 LEU"]

    def _one_residue_structure():
        st = gemmi.Structure()
        st.spacegroup_hm = "P 1"
        st.cell = gemmi.UnitCell(40, 40, 40, 90, 90, 90)
        mdl, ch = gemmi.Model("1"), gemmi.Chain("A")
        res = gemmi.Residue()
        res.name, res.seqid = "ASP", gemmi.SeqId(10, " ")
        for nm, xyz in (("N", (0, 0, 0)), ("CA", (1.5, 0, 0)),
                        ("C", (2.2, 1.2, 0)), ("O", (3.4, 1.2, 0)),
                        ("CB", (2.0, -1.0, 1.0))):
            at = gemmi.Atom()
            at.name, at.occ, at.b_iso = nm, 1.0, 30.0
            at.element = gemmi.Element(nm if nm in ("N", "O") else "C")
            at.pos = gemmi.Position(*xyz)
            res.add_atom(at)
        ch.add_residue(res)
        mdl.add_chain(ch)
        st.add_model(mdl)
        return st

    class _OneComponent:
        rt = object()

        def get(self, name):
            return self

    def _verdict(after_overlap, out_dir):
        """resolve()'s state with the relief as the only free quantity."""
        saved = (declash.plan, _mp.measure, _mp.clash_pairs,
                 gemmi.read_structure, _lib.restraints, _rs.refine_residue)
        try:
            declash.plan = lambda *a, **k: {
                "state": "MEASURED",
                "contacts": [{"act": True, "overlap": 0.600,
                              "residues": list(_pair),
                              "weak_side": ["A", 10]}],
                "residues_to_act": [("A", 10)]}
            _mp.measure = lambda *a, **k: {"clashscore": 3.0,
                                           "rotamer_outlier_percent": 2.0}
            _mp.clash_pairs = lambda *a, **k: {
                "pairs": [{"residues": list(_pair),
                           "overlap": after_overlap}]}
            gemmi.read_structure = lambda *a, **k: _one_residue_structure()
            _lib.restraints = lambda *a, **k: _OneComponent()
            _rs.refine_residue = lambda *a, **k: {"declined": None,
                                                  "gain": 0.4}
            return declash.resolve(
                "model.cif", object(),
                str(pathlib.Path(out_dir) / f"{after_overlap}.cif"))
        finally:
            (declash.plan, _mp.measure, _mp.clash_pairs,
             gemmi.read_structure, _lib.restraints,
             _rs.refine_residue) = saved

    try:
        with tempfile.TemporaryDirectory(prefix="declash_relief_") as tmp:
            kept = _verdict(0.580, tmp)
            moved = _verdict(0.100, tmp)
    except Exception as exc:                                   # noqa: BLE001
        check("a target that barely moved is refused",
              False, f"{type(exc).__name__}: {exc}")
        check("and one that shrank by 0.500 is written",
              False, f"{type(exc).__name__}: {exc}")
    else:
        check("a target that barely moved is refused",
              kept.get("state") == "REFUSED" and not kept.get("written"),
              f"0.600 to 0.580 gave {kept.get('state')!r}, "
              f"written={kept.get('written')!r}")
        check("and one that shrank by 0.500 is written",
              moved.get("state") == "WRITTEN" and moved.get("written"),
              f"0.600 to 0.100 gave {moved.get('state')!r}, "
              f"written={moved.get('written')!r}")

    # 8b. The bar decides, in both directions. The presence of a name
    #     and of a substring is satisfied by any value of MIN_RELIEF, so
    #     the verdict is driven through resolve() itself with everything
    #     it consults replaced by a stated value, and the only quantity
    #     deciding the outcome is the relief. One targeted pair at a
    #     0.600 overlap: shrinking it to 0.580 is 0.020 and is REFUSED,
    #     shrinking it to 0.100 is 0.500 and is WRITTEN. MolProbity
    #     prints overlaps to 0.001 and calls a contact a clash at a
    #     0.400 overlap, so a usable bar lies between those two values.
    #     The arms bracket it: a bar at or below 0.020 fails the first
    #     and a bar above 0.500 fails the second.
    import tempfile
    import gemmi
    from depverdict.geometry import library as _lib
    from depverdict.geometry import real_space as _rs
    from depverdict.validate import molprobity as _mp

    _pair = ["A/10 ASP", "A/20 LEU"]

    def _one_residue_structure():
        st = gemmi.Structure()
        st.spacegroup_hm = "P 1"
        st.cell = gemmi.UnitCell(40, 40, 40, 90, 90, 90)
        mdl, ch = gemmi.Model("1"), gemmi.Chain("A")
        res = gemmi.Residue()
        res.name, res.seqid = "ASP", gemmi.SeqId(10, " ")
        for nm, xyz in (("N", (0, 0, 0)), ("CA", (1.5, 0, 0)),
                        ("C", (2.2, 1.2, 0)), ("O", (3.4, 1.2, 0)),
                        ("CB", (2.0, -1.0, 1.0))):
            at = gemmi.Atom()
            at.name, at.occ, at.b_iso = nm, 1.0, 30.0
            at.element = gemmi.Element(nm if nm in ("N", "O") else "C")
            at.pos = gemmi.Position(*xyz)
            res.add_atom(at)
        ch.add_residue(res)
        mdl.add_chain(ch)
        st.add_model(mdl)
        return st

    class _OneComponent:
        rt = object()

        def get(self, name):
            return self

    def _verdict(after_overlap, out_dir):
        """resolve()'s state with the relief as the only free quantity."""
        saved = (declash.plan, _mp.measure, _mp.clash_pairs,
                 gemmi.read_structure, _lib.restraints, _rs.refine_residue)
        try:
            declash.plan = lambda *a, **k: {
                "state": "MEASURED",
                "contacts": [{"act": True, "overlap": 0.600,
                              "residues": list(_pair),
                              "weak_side": ["A", 10]}],
                "residues_to_act": [("A", 10)]}
            _mp.measure = lambda *a, **k: {"clashscore": 3.0,
                                           "rotamer_outlier_percent": 2.0}
            _mp.clash_pairs = lambda *a, **k: {
                "pairs": [{"residues": list(_pair),
                           "overlap": after_overlap}]}
            gemmi.read_structure = lambda *a, **k: _one_residue_structure()
            _lib.restraints = lambda *a, **k: _OneComponent()
            _rs.refine_residue = lambda *a, **k: {"declined": None,
                                                  "gain": 0.4}
            return declash.resolve(
                "model.cif", object(),
                str(pathlib.Path(out_dir) / f"{after_overlap}.cif"))
        finally:
            (declash.plan, _mp.measure, _mp.clash_pairs,
             gemmi.read_structure, _lib.restraints,
             _rs.refine_residue) = saved

    try:
        with tempfile.TemporaryDirectory(prefix="declash_relief_") as tmp:
            kept = _verdict(0.580, tmp)
            moved = _verdict(0.100, tmp)
    except Exception as exc:                                   # noqa: BLE001
        check("a target that barely moved is refused",
              False, f"{type(exc).__name__}: {exc}")
        check("and one that shrank by 0.500 is written",
              False, f"{type(exc).__name__}: {exc}")
    else:
        check("a target that barely moved is refused",
              kept.get("state") == "REFUSED" and not kept.get("written"),
              f"0.600 to 0.580 gave {kept.get('state')!r}, "
              f"written={kept.get('written')!r}")
        check("and one that shrank by 0.500 is written",
              moved.get("state") == "WRITTEN" and moved.get("written"),
              f"0.600 to 0.100 gave {moved.get('state')!r}, "
              f"written={moved.get('written')!r}")

    # 9. Plan and write are separate, so the decision can be read before
    #    anything moves.
    check("planning is separable from writing",
          callable(getattr(declash, "plan", None)), "no plan()")

    bad = [n for n, ok, _ in results if not ok]
    print()
    print(f"  {len(results) - len(bad)} of {len(results)} control(s) passed")
    print("  WHAT THIS DOES NOT ESTABLISH: that a move it accepts is "
          "RIGHT. It establishes that the operation is reachable, that "
          "its claim carries the stricter density condition, that its "
          "refusals are declared rather than implied, and that the "
          "quantity it selects by is not the quantity it is judged on.")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
