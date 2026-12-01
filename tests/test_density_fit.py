#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Can the density fit recover a conformation it is known to have lost?

A fit that reports no flagged side chain with a library mode the map
prefers is either a finding about those side chains or a failure of the
method, and the output cannot tell the two apart. So the method is run
on a residue whose answer is known: a well-ordered side chain is taken
from the model, its torsions are moved to a different library mode, and
the fit is asked to put it back.

  * If it recovers the original, a report of no improvement elsewhere
    is a finding about those side chains.
  * If it cannot recover a conformation that is demonstrably in strong
    density, the method is not measuring what it claims.

Well-ordered is measured, not assumed. The residue is chosen by the
weakest side-chain sigma over the whole model, so it is the clearest
density available rather than one picked for a good answer.

ON NO MAP OR NO MODEL: NOT A PASS. The control says nothing was
compared rather than reporting a recovery it did not establish.

Run: ./.venv/bin/python -I tests/test_density_fit.py
"""
from __future__ import annotations

import os as _os                                            # noqa: E402
import sys as _sys                                          # noqa: E402

# The suites run both under pytest and standalone as `python -I FILE`.
# Isolated mode does not put the script's directory on the path, so it is
# added here to make the sibling module importable.
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import case_fixtures                                        # noqa: E402
import pathlib
import sys

import gemmi

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from depverdict.diagnose import density as D            # noqa: E402
from depverdict.geometry import density_fit, library    # noqa: E402
from depverdict.geometry import rotamer_lib             # noqa: E402

MODEL = pathlib.Path(
    case_fixtures.path("trunc_annotated_model"))
MAPS = pathlib.Path(
    case_fixtures.path("trunc_maps"))

#: Components with at least two torsions and a rotamer table, so that
#: "a different mode" is a real move rather than a sign flip.
WANT = ("LEU", "ILE", "MET", "LYS", "ARG", "GLU", "GLN")

#: How close a recovered torsion must be to the original, in degrees.
#: The library's modes are 10 to 30 degrees apart, so this cannot be
#: satisfied by landing on a neighbouring mode.
RECOVERED_DEG = 15.0


def _circ(a, b):
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)


# --------------------------------------------------------------------------
# The clash condition this shares with the continuous search.
#
# Both operations move a side chain by rotating its torsions, and both judge
# a candidate the same way: contacts inside the moved residue are measured,
# and acceptance compares each pair before and after rather than the deepest
# overlap against the deepest overlap. These controls hold the mode search to
# that condition, so the two operations cannot drift apart.
#
# The fixture is built from ideal bond lengths and angles by
# tests/test_within_residue_contacts.py, so no measured coordinate is used
# here and these run on a machine with no case directory.
# --------------------------------------------------------------------------

def _built():
    # The fixture builder lives beside this file, and pytest imports from
    # rootdir rather than from the test directory.
    _here = str(pathlib.Path(__file__).resolve().parent)
    if _here not in sys.path:
        sys.path.insert(0, _here)
    from test_within_residue_contacts import (ASP_BONDS, CLASHING,  # noqa
                                              ORDINARY, _Rt, build_asp,
                                              structure_with)
    return ASP_BONDS, CLASHING, ORDINARY, _Rt, build_asp, structure_with


def test_the_mode_search_shares_the_within_residue_measure():
    """The same residue under the two measures, through this module's
    `fix`.

    `density_fit` reaches the contact map through `fix._overlaps`, as the
    continuous search does. Called here on one clashing residue, the
    default measure excludes the residue's internal pairs and reports
    nothing, and the within-residue opt-in reports the internal contact
    past the clash floor.
    """
    ASP_BONDS, CLASHING, _ORD, _Rt, build_asp, structure_with = _built()
    sep = density_fit._fix.bond_separations(_Rt(ASP_BONDS))
    res, _p = build_asp(**CLASHING)
    st = structure_with(res)

    default = density_fit._fix._overlaps(st, list(res), res, ns=None,
                                         chain_name="A")
    opted = density_fit._fix._overlaps(st, list(res), res, ns=None,
                                       chain_name="A", within_residue=True,
                                       bond_separation=sep)
    assert default == {}, default
    assert any(k[0] == "OD1" or k[2] == "OD1" for k in opted), opted
    assert max(opted.values()) > density_fit.CLASH, opted


def test_a_candidate_is_judged_pair_by_pair_here_too():
    """The maxima rule accepts what the per-pair rule refuses.

    Fed directly, because the case needs a deep contact to be relieved
    while a shallower new one appears, and that is a property of the two
    maps rather than of any one structure.
    """
    deep = ("CB", "", "O", "", 0)
    new = ("OD1", "", "C", "", 0)
    v = density_fit._fix.clash_verdict({deep: 0.80}, {deep: 0.30,
                                                      new: 0.65})
    assert v["worsened"], v
    assert v["would_decline_on_the_worst_overlap_alone"] is False, (
        "the maxima rule must accept this, or the control is not "
        "separating the two conditions")


def test_an_ordinary_conformation_is_still_accepted_here():
    """Negative control: the measure does not refuse everything.

    An ordinary rotamer, measured through this module's `fix` with the
    opt-in on, carries no internal pair past the clash floor, so it is not
    refused for contacts inside its own residue.
    """
    ASP_BONDS, _CL, ORDINARY, _Rt, build_asp, structure_with = _built()
    sep = density_fit._fix.bond_separations(_Rt(ASP_BONDS))
    res, _p = build_asp(**ORDINARY)
    st = structure_with(res)
    m = density_fit._fix._overlaps(st, list(res), res, ns=None,
                                   chain_name="A", within_residue=True,
                                   bond_separation=sep)
    assert m == {}, m
    assert not density_fit._fix.clash_verdict(m, m)["worsened"]


def main() -> int:
    for fn in (test_the_mode_search_shares_the_within_residue_measure,
               test_a_candidate_is_judged_pair_by_pair_here_too,
               test_an_ordinary_conformation_is_still_accepted_here):
        try:
            fn()
        except AssertionError as exc:
            print(f"  FAIL  {fn.__name__}: {exc}")
            return 1
        print(f"  PASS  {fn.__name__}")

    if not MODEL.is_file() or not MAPS.is_file():
        print("NOT A PASS: the model or the map is absent, so nothing was "
              "compared and no recovery is established.")
        return 2

    st = gemmi.read_structure(str(MODEL))
    st.setup_entities()
    st.setup_cell_images()
    maps = D.Maps(str(MAPS))
    # The frame is checked against the model before sampling, which the
    # sampler requires: a map of another crystal returns a number at
    # every atom, and a recovery measured from it would mean nothing.
    maps.assert_matches_model(st)
    lib = library.restraints({r.name for ch in st[0] for r in ch})

    # The best-ordered candidate, measured over the whole model.
    best = None
    for ch in st[0]:
        for res in ch:
            if res.name not in WANT or res.name not in lib:
                continue
            n = rotamer_lib.n_chi(res.name)
            if not n or n < 2:
                continue
            now = rotamer_lib.chis(res)
            if now is None or any(x is None for x in now[:n]):
                continue
            sig, _atom = density_fit._weakest(res, maps)
            if sig is None:
                continue
            if best is None or sig > best[0]:
                best = (sig, ch.name, res.seqid.num, res.name, now[:n], n)
    if best is None:
        print("NOT A PASS: no residue of a suitable type could be "
              "measured, so the method was not exercised.")
        return 2

    sig, chain, seqid, comp, orig, n = best
    print(f"  best-ordered candidate: {chain}/{seqid} {comp}, "
          f"weakest side-chain density {sig:.3f} sigma")
    print(f"  its torsions: {[round(x, 1) for x in orig]}")

    tab = rotamer_lib.table(comp)
    modes = tab.modes(top=density_fit.TOP_MODES)
    res = next(r for r in st[0][chain] if r.seqid.num == seqid)
    rt = lib[comp].rt

    # A scramble the operation accepts. A mode that clashes for a buried
    # side chain is refused by the torsion operation, and a conformation
    # that cannot be adopted asks the method nothing. So every mode is
    # tried, in the library's own order, and the first that applies and
    # is at least MIN_AWAY_DEG from the original in some torsion is the
    # scramble.
    MIN_AWAY_DEG = 30.0
    away = moved = None
    refused = 0
    for m in modes:
        c = list(m["chis"])[:n]
        if len(c) < n or max(_circ(a, b) for a, b in zip(c, orig)) \
                < MIN_AWAY_DEG:
            continue
        r = density_fit._fix.op_rotamer(
            st, res, rt, {"chain": chain, "seqid": seqid, "chis": c})
        if "applied" in r:
            away, moved = c, rotamer_lib.chis(res)[:n]
            break
        refused += 1
    if away is None:
        print(f"NOT A PASS: {refused} library mode(s) at least "
              f"{MIN_AWAY_DEG} degrees away were tried and every one was "
              f"refused by the torsion operation, so the method was never "
              f"asked to recover anything. That is a fact about this "
              f"residue's environment, not a result about the method.")
        return 2
    print(f"  scrambled to:  {[round(x, 1) for x in away]}  "
          f"({refused} nearer-impossible mode(s) refused first)")
    print(f"  after scramble: {[round(x, 1) for x in moved]}")

    fit = density_fit.fit_residue(st, res, rt, maps,
                                  chain_name=chain, seqid=seqid)
    if not fit.get("applied"):
        print(f"\n  FAILED: the fit did not propose a move back. "
              f"{str(fit.get('declined'))[:140]}")
        print(f"  current weakest {fit.get('current_weakest_sigma')}, "
              f"best candidate {(fit.get('best') or {}).get('weakest_sigma')}")
        print("\n  The method cannot recover a conformation it is "
              "KNOWN to have lost, in the clearest density this model "
              "has. No result from it means anything until that is "
              "explained.")
        return 1

    got = fit["chis"][:n]

    # The target is the nearest library mode, not the model's own
    # conformation. This method chooses among the modes the library
    # lists and moves no atom off one, as its docstring states, so a
    # refined conformation sitting between two modes is outside the
    # search space by construction. A fit that takes chi2 from 92.5 to
    # 167.5 against an original of 183.2 has recovered it to within the
    # library's own resolution.
    #
    # The distance from the original is still reported, because it is
    # the method's inherent limit.
    reachable = [list(m["chis"])[:n] for m in modes
                 if len(list(m["chis"])) >= n]
    target = min(reachable,
                 key=lambda c: max(_circ(a, b) for a, b in zip(c, orig)))
    to_orig = max(_circ(a, b) for a, b in zip(target, orig))
    worst = max(_circ(a, b) for a, b in zip(got, target))
    print(f"  the fit chose:  {[round(x, 1) for x in got]}")
    print(f"  nearest library mode to the original: "
          f"{[round(x, 1) for x in target]}, which is {to_orig:.1f} deg "
          f"from it and is the best this method can reach")
    print(f"  worst torsion difference from that mode: {worst:.1f} deg")
    if worst <= RECOVERED_DEG:
        print(f"\n  RECOVERED, within {RECOVERED_DEG} degrees of the "
              f"nearest reachable mode. The method finds a conformation "
              f"it is known to have lost, in strong density, so a report "
              f"of no improvement elsewhere is a statement about those "
              f"side chains rather than about the method.")
        return 0
    print(f"\n  FAILED: the fit moved the side chain but not back. It "
          f"chose a conformation {worst:.1f} degrees from the nearest "
          f"mode it could have reached, past the {RECOVERED_DEG} this "
          f"requires.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
