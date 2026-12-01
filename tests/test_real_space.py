#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Does the continuous search beat the one bounded by a library?

`density_fit` chooses among the rotamer library's modes, so the closest
it can come to a conformation is the nearest mode. On the recovery
control it lands exactly on that mode, `19.5` degrees from the
conformation to be found. The distance is the library's spacing and no
mode search can do better. A continuous search over the same torsions
has no such bound.

The two are therefore run on the same scramble of the same residue and
compared, and the comparison can go either way:

  * if the continuous search lands closer to the original, the gap is
    the value of searching between modes, and `main` returns 0;
  * if it lands no closer, it is a more expensive way to reach the same
    answer, and `main` returns 1.

A second group of controls runs the within-residue clash condition and
the row accounting of `apply_fits` on the worked case.

ON NOTHING: with no map or no model the outcome is NOT A PASS. Nothing
is compared and nothing is claimed.

Run: ./.venv/bin/python -I tests/test_real_space.py
"""
from __future__ import annotations

import os as _os                                            # noqa: E402
import sys as _sys                                          # noqa: E402

# The suites run both under pytest and standalone as `python -I FILE`.
# Isolated mode does not put the script's directory on the path, so the
# directory is added here to make the sibling module importable.
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import case_fixtures                                        # noqa: E402
import pathlib
import sys

import gemmi

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from depverdict.diagnose import density as D                   # noqa: E402
from depverdict.geometry import density_fit, library           # noqa: E402
from depverdict.geometry import real_space, rotamer_lib        # noqa: E402

MODEL = pathlib.Path(
    case_fixtures.path("trunc_annotated_model"))
MAPS = pathlib.Path(
    case_fixtures.path("trunc_maps"))

WANT = ("LEU", "ILE", "MET", "LYS", "ARG", "GLU", "GLN")
MIN_AWAY_DEG = 30.0

# --------------------------------------------------------------------------
# The worked case for the within-residue clash condition.
#
# A continuous torsion refit of one structure moved a set of side chains.
# The validation report on the result carried new clashing pairs, every
# one of them in a residue the refit had moved. Some were
# inside the moved residue itself. A contact measure that excludes the
# whole residue cannot see those: it reports a worst overlap of
# 0.000 A before and 0.000 A after on two of the three residues concerned.
# The controls below measure the same models with the residue's own atoms
# included.
#
# The paths are resolved through `case_fixtures`, because the case is
# unpublished and is held outside the repository. Where it is absent the
# controls report that they could not run rather than passing.
# --------------------------------------------------------------------------
CASE_IN = pathlib.Path(
    case_fixtures.path("full_round5_model"))
CASE_OUT = pathlib.Path(
    case_fixtures.path("full_real_space_model"))
CASE_MAPS = pathlib.Path(
    case_fixtures.path("full_maps"))

#: The five intra-residue pairs the validation service reported as new,
#: and the conformation the refit chose at each residue, from the local
#: fixture map. Empty where the map does not hold them, and then the
#: controls below report that they could not run.
E = case_fixtures.expected("real_space")
FLAGGED = tuple(tuple(x) for x in E["flagged"]) if E else ()
CHOSE = ({(c, s): list(v) for c, s, v in E["chose"]} if E else {})


def _circ(a, b):
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)


# ======================================================================
# The clash condition and the row accounting, on the worked case
# ======================================================================

def _case_files_present() -> bool:
    return (CASE_IN.is_file() and CASE_OUT.is_file()
            and CASE_MAPS.is_file() and bool(E))


def _skip_without_the_case():
    """Skip a control whose inputs are absent. A skip is not a pass.

    The case is unpublished coordinates held outside the repository.
    Where they are absent nothing is compared, so nothing is established
    either way.
    """
    import pytest
    pytest.skip("the case directory is not on this machine, so the "
                "demonstration could not be re-run and nothing is "
                "established by its absence")


def _read(path):
    st = gemmi.read_structure(str(path))
    st.setup_entities()
    st.setup_cell_images()
    lib = library.restraints({r.name for ch in st[0] for r in ch})
    return st, lib


def _both_measures(st, lib, chain, seqid):
    """The two contact maps for one residue, with what they were built from.

    `old` excludes the whole residue from its own contacts. `new` also
    reports pairs inside the residue, where the two atoms are far enough
    apart in the bond graph. Returns the residue, its restraints, the
    bond separations, `old` and `new`.
    """
    res = next(r for r in st[0][chain] if r.seqid.num == seqid)
    rt = lib[res.name].rt
    sep = real_space._fix.bond_separations(rt)
    old = real_space._fix._overlaps(st, list(res), res, ns=None,
                                    chain_name=chain)
    new = real_space._fix._overlaps(st, list(res), res, ns=None,
                                    chain_name=chain, within_residue=True,
                                    bond_separation=sep)
    return res, rt, sep, old, new


def _pair(m, a, b):
    return m.get((a, "", b, "", 0), m.get((b, "", a, "", 0)))


def check_the_flagged_contacts_are_now_visible() -> list:
    """Positive control. The five pairs, in the refitted model.

    Each is absent from the whole-residue measure and present, above the
    clash threshold, in the within-residue measure. Returns the lines to
    print and raises on failure, so both entry points behave the same way.
    """
    st, lib = _read(CASE_OUT)
    lines = []
    for chain, seqid, a, b in FLAGGED:
        _res, _rt, _sep, old, new = _both_measures(st, lib, chain, seqid)
        o, n = _pair(old, a, b), _pair(new, a, b)
        assert o is None, (
            f"{chain}/{seqid} {a}-{b} is visible to the OLD measure, so "
            f"this control does not separate the two measures: {o}")
        assert n is not None and n > real_space.CLASH, (
            f"{chain}/{seqid} {a}-{b} is still invisible to the new "
            f"measure: {n}")
        lines.append(f"    {chain}/{seqid} {a}-{b}: old measure absent, "
                     f"new measure {n:.3f} A of overlap")
    return lines


def check_the_conformation_it_chose_is_now_refused() -> list:
    """Positive control for the decision rather than the measurement.

    The torsion set the refit wrote is applied to the model it was built
    from, and both conditions are evaluated. Over the whole-residue
    measure neither the per-pair rule nor the comparison of maxima refuses
    it. Over the within-residue measure the per-pair rule refuses it and
    names the pairs.
    """
    st, lib = _read(CASE_IN)
    lines = []
    for (chain, seqid), chis in CHOSE.items():
        res, rt, sep, old_b, new_b = _both_measures(st, lib, chain, seqid)
        r = real_space._fix.op_rotamer(
            st, res, rt, {"chain": chain, "seqid": seqid, "chis": chis})
        assert "applied" in r, (chain, seqid, r)
        old_a = real_space._fix._overlaps(st, list(res), res, ns=None,
                                          chain_name=chain)
        new_a = real_space._fix._overlaps(
            st, list(res), res, ns=None, chain_name=chain,
            within_residue=True, bond_separation=sep)
        vo = real_space._fix.clash_verdict(old_b, old_a)
        vn = real_space._fix.clash_verdict(new_b, new_a)
        assert not vo["worsened"], (
            f"{chain}/{seqid} is refused by the OLD measure too, so this "
            f"control no longer separates the two: {vo['worsened']}")
        assert not vo["would_decline_on_the_worst_overlap_alone"], (
            f"{chain}/{seqid}: the maxima rule already refuses this, so "
            f"the two conditions are not separated: {vo}")
        assert vn["worsened"], (
            f"{chain}/{seqid}: the new condition accepts the conformation "
            f"that produced the flagged contacts")
        lines.append(f"    {chain}/{seqid} -> {chis}: old condition "
                     f"accepts, new condition refuses "
                     f"{len(vn['worsened'])} pair(s): "
                     f"{'; '.join(vn['worsened'])}")
    return lines


def check_the_depositor_model_is_not_newly_unrefinable() -> list:
    """Negative control. What the within-residue measure still accepts.

    A measure that reported a residue's whole interior would refuse every
    conformation of every residue. The model as the depositor refined it
    is therefore measured residue by residue, and the count that reads as
    internally clashing has to stay small.

    The bar was set before the count was taken: at most one residue in
    twenty, the rate at which the measure would begin to refuse
    conformations generally. On the worked case the count is well inside
    that bar, and none of them is a pair the validation report calls a
    clash. Two of them are an aspartate's own N against its OD1,
    reported because the hydrogen-bond window
    is not applied at four bonds of separation. Both are present
    identically before and after any move, so the per-pair comparison
    does not count them against an operation.
    """
    st, lib = _read(CASE_IN)
    hit, total = [], 0
    for ch in st[0]:
        for res in ch:
            if res.name not in lib:
                continue
            total += 1
            sep = real_space._fix.bond_separations(lib[res.name].rt)
            old = real_space._fix._overlaps(
                st, list(res), res, ns=None, chain_name=ch.name)
            m = real_space._fix._overlaps(
                st, list(res), res, ns=None, chain_name=ch.name,
                within_residue=True, bond_separation=sep)
            # The within-residue pairs are taken as the difference
            # between the two maps, which names them exactly. Testing
            # whether both atom names belong to the residue does not: a
            # contact with the next residue's N is keyed on a name this
            # residue also carries, and that test misreports dozens of
            # residues on a worked structure.
            inside = {k: v for k, v in m.items()
                      if k not in old and v > real_space.CLASH}
            if inside:
                hit.append(f"{ch.name}/{res.seqid.num} {res.name} "
                           f"{sorted(inside)}")
    assert total > 100, f"only {total} residues were measured"
    assert len(hit) <= total // 20, (
        f"{len(hit)} of {total} residues read as internally clashing in "
        f"the model as the depositor refined it. The measure would refuse "
        f"conformations everywhere: {hit[:6]}")
    for chain, seqid, a, b in FLAGGED:
        _res, _rt, _sep, _old, new = _both_measures(st, lib, chain, seqid)
        got = _pair(new, a, b)
        assert got is None or got <= real_space.CLASH, (
            f"{chain}/{seqid} {a}-{b} already clashes in the input, so "
            f"the refit did not create it and the attribution is wrong: "
            f"{got}")
    return [f"    {len(hit)} of {total} residues in the depositor's own "
            f"model read as internally clashing, and none of the five "
            f"flagged pairs is among them"]


def check_every_target_leaves_a_row() -> list:
    """Applied plus declined plus skipped accounts for every target.

    A record that lists only applied and declined operations cannot say
    whether a target absent from both was examined. On the worked case
    that is about a tenth of the targets. The
    targets here are two real residues, a glycine, which has no side-chain
    torsion, and two the model does not carry.
    """
    import shutil
    import tempfile

    st, lib = _read(CASE_IN)
    gly = next(((ch.name, r.seqid.num) for ch in st[0] for r in ch
                if r.name == "GLY"), None)
    assert gly is not None, "the model carries no glycine to skip"
    targets = ({tuple(t) for t in E["refit_targets"]}
               | {gly, ("A", 999999), ("ZZ", 1)})

    out = pathlib.Path(tempfile.mkdtemp(prefix="depverdict_rs_control_"))
    try:
        rec = real_space.apply_fits(str(CASE_IN), str(CASE_MAPS), str(out),
                                    targets=targets)
    finally:
        shutil.rmtree(out, ignore_errors=True)

    n = rec["n_applied"] + rec["n_declined"] + rec["n_skipped"]
    assert n == rec["n_targets"] == len(targets), (
        f"{rec['n_applied']} + {rec['n_declined']} + {rec['n_skipped']} "
        f"= {n}, against {rec['n_targets']} target(s)")
    seen = {tuple(r["target"]) for r in (rec["operations_applied"]
                                         + rec["operations_declined"]
                                         + rec["operations_skipped"])}
    assert seen == {(c, i) for c, i in targets}, seen

    why = {tuple(r["target"]): r["skipped"]
           for r in rec["operations_skipped"]}
    assert gly in why and "torsion" in why[gly], why
    for absent in (("A", 999999), ("ZZ", 1)):
        assert absent in why, why
        assert "no residue" in why[absent], why[absent]
    return [f"    {rec['n_applied']} applied + {rec['n_declined']} "
            f"declined + {rec['n_skipped']} skipped = {n} rows against "
            f"{rec['n_targets']} targets, and every skip carries a reason"]


def check_the_row_that_used_to_vanish_is_now_a_skip() -> list:
    """A decline that carries no density measurement is filed as a skip.

    `apply_fits` files a result that was not applied as a decline when it
    carries a density measurement and as a skip when it carries none, as
    when the component has no torsion or the map cannot be read there.
    Here every residue is made to return a decline with no measurement,
    so each of the five targets comes back as a skip with its reason and
    the counts close.
    """
    import shutil
    import tempfile

    st, lib = _read(CASE_IN)
    targets = set(sorted((ch.name, r.seqid.num) for ch in st[0] for r in ch
                         if r.name in lib)[:5])
    assert len(targets) == 5, targets

    real = real_space.refine_residue

    def stub(*a, **k):
        return {"declined": "a decline carrying no density measurement",
                "comp": "XXX"}

    out = pathlib.Path(tempfile.mkdtemp(prefix="depverdict_rs_rows_"))
    try:
        real_space.refine_residue = stub
        rec = real_space.apply_fits(str(CASE_IN), str(CASE_MAPS), str(out),
                                    targets=targets)
    finally:
        real_space.refine_residue = real
        shutil.rmtree(out, ignore_errors=True)

    assert rec["n_applied"] == 0 and rec["n_declined"] == 0, rec
    assert rec["n_skipped"] == len(targets), rec
    assert (rec["n_applied"] + rec["n_declined"] + rec["n_skipped"]
            == rec["n_targets"] == len(targets)), rec
    for r in rec["operations_skipped"]:
        assert "no density measurement" in r["skipped"], r
    return [f"    {rec['n_skipped']} decline(s) carrying no density "
            f"measurement became skips with reasons, and "
            f"{rec['counts_close_means']}"]


CHECKS = (
    ("the flagged contacts are now visible",
     check_the_flagged_contacts_are_now_visible),
    ("the conformation it chose is now refused",
     check_the_conformation_it_chose_is_now_refused),
    ("the depositor's model is not newly unrefinable",
     check_the_depositor_model_is_not_newly_unrefinable),
    ("every target leaves a row", check_every_target_leaves_a_row),
    ("the row that used to vanish is now a skip",
     check_the_row_that_used_to_vanish_is_now_a_skip),
)


def test_the_flagged_contacts_are_now_visible():
    if not _case_files_present():
        _skip_without_the_case()
    for line in check_the_flagged_contacts_are_now_visible():
        print(line)


def test_the_conformation_it_chose_is_now_refused():
    if not _case_files_present():
        _skip_without_the_case()
    for line in check_the_conformation_it_chose_is_now_refused():
        print(line)


def test_the_depositor_model_is_not_newly_unrefinable():
    if not _case_files_present():
        _skip_without_the_case()
    for line in check_the_depositor_model_is_not_newly_unrefinable():
        print(line)


def test_every_target_leaves_a_row():
    if not _case_files_present():
        _skip_without_the_case()
    for line in check_every_target_leaves_a_row():
        print(line)


def test_the_row_that_used_to_vanish_is_now_a_skip():
    if not _case_files_present():
        _skip_without_the_case()
    for line in check_the_row_that_used_to_vanish_is_now_a_skip():
        print(line)


def run_case_controls() -> int:
    """0 every control passed, 1 one failed, 2 nothing could be run."""
    if not _case_files_present():
        print("NOT A PASS: the case directory is absent, so the "
              "demonstration could not be re-run.")
        return 2
    bad = 0
    for name, fn in CHECKS:
        try:
            lines = fn()
        except AssertionError as exc:
            bad += 1
            print(f"  FAIL  {name}: {exc}")
        else:
            print(f"  PASS  {name}")
            for line in lines:
                print(line)
    return 1 if bad else 0


def main() -> int:
    if not MODEL.is_file() or not MAPS.is_file():
        print("NOT A PASS: the model or the map is absent, so nothing "
              "was compared.")
        return 2

    st = gemmi.read_structure(str(MODEL))
    st.setup_entities()
    st.setup_cell_images()
    maps = D.Maps(str(MAPS))
    maps.assert_matches_model(st)
    lib = library.restraints({r.name for ch in st[0] for r in ch})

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
            sig, _a = density_fit._weakest(res, maps)
            if sig is None:
                continue
            if best is None or sig > best[0]:
                best = (sig, ch.name, res.seqid.num, res.name, now[:n], n)
    if best is None:
        print("NOT A PASS: no suitable residue could be measured.")
        return 2

    sig, chain, seqid, comp, orig, n = best
    print(f"  residue {chain}/{seqid} {comp}, weakest side-chain density "
          f"{sig:.3f} sigma")
    print(f"  original torsions: {[round(x, 1) for x in orig]}")

    res = next(r for r in st[0][chain] if r.seqid.num == seqid)
    rt = lib[comp].rt
    tab = rotamer_lib.table(comp)
    modes = tab.modes(top=density_fit.TOP_MODES)

    away = None
    for m in modes:
        c = list(m["chis"])[:n]
        if len(c) < n or max(_circ(a, b) for a, b in zip(c, orig)) \
                < MIN_AWAY_DEG:
            continue
        r = density_fit._fix.op_rotamer(
            st, res, rt, {"chain": chain, "seqid": seqid, "chis": c})
        if "applied" in r:
            away = c
            break
    if away is None:
        print("NOT A PASS: no reachable scramble, so neither method was "
              "asked anything.")
        return 2
    scrambled = [float(x) for x in rotamer_lib.chis(res)[:n]]
    print(f"  scrambled to:      {[round(x, 1) for x in scrambled]}")

    # The mode search, from the scramble.
    fit = density_fit.fit_residue(st, res, rt, maps,
                                  chain_name=chain, seqid=seqid)
    mode_chis = fit.get("chis") or (fit.get("best") or {}).get("chis")
    # The continuous search, from the same scramble. fit_residue restores
    # the residue, so the starting point is identical.
    now = [round(x, 1) for x in rotamer_lib.chis(res)[:n]]
    if now != [round(x, 1) for x in scrambled]:
        print(f"NOT A PASS: the mode search left the residue at {now}, "
              f"not at the scramble {[round(x, 1) for x in scrambled]}, "
              f"so the two methods did not start from the same place.")
        return 2
    ref = real_space.refine_residue(st, res, rt, maps,
                                    chain_name=chain, seqid=seqid)
    rs_chis = ref.get("refined_chis")

    if mode_chis is None or rs_chis is None:
        print(f"NOT A PASS: one method returned no conformation. "
              f"mode={mode_chis} real-space={rs_chis}")
        return 2

    d_mode = max(_circ(a, b) for a, b in zip(mode_chis[:n], orig))
    d_rs = max(_circ(a, b) for a, b in zip(rs_chis[:n], orig))
    print(f"\n  mode search chose:  {[round(x, 1) for x in mode_chis[:n]]}"
          f"   {d_mode:.1f} deg from the original")
    print(f"  real space chose:   {[round(x, 1) for x in rs_chis[:n]]}"
          f"   {d_rs:.1f} deg from the original")
    print(f"  real space evaluated {ref.get('conformations_evaluated')} "
          f"conformations over {len(ref.get('sweeps') or [])} sweep(s)")
    print(f"  weakest sigma: {ref.get('weakest_before')} -> "
          f"{ref.get('weakest_after')}, sum "
          f"{ref.get('sum_sigma_before')} -> {ref.get('sum_sigma_after')}")

    if d_rs < d_mode:
        print(f"\n  CLOSER by {d_mode - d_rs:.1f} degrees. Searching "
              f"between the library's modes recovers a conformation the "
              f"mode search cannot reach, which is the capability this "
              f"module exists for.")
        return 0
    if d_rs == d_mode:
        print(f"\n  NO CLOSER. Both land {d_rs:.1f} degrees from the "
              f"original, so on this residue the continuous search buys "
              f"nothing over the mode search and its extra cost is not "
              f"earned here.")
        return 1
    print(f"\n  WORSE by {d_rs - d_mode:.1f} degrees. The continuous "
          f"search moved further from the conformation it was asked to "
          f"recover than the mode search did, which means its target is "
          f"not finding what a refinement found.")
    return 1


if __name__ == "__main__":
    print("== the clash condition, on the worked case")
    _rc = run_case_controls()
    print("\n== does the continuous search beat the mode search")
    _rc2 = main()
    raise SystemExit(max(_rc, _rc2) if _rc != 2 else max(2, _rc2))
