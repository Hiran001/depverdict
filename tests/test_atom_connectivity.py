#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Controls for `entity.atom_connectivity`: a hole fires, a truncation does not.

The negative arm carries the most weight. Cutting a side chain to its last
ordered atom is what this package recommends where the outer atoms are not
supported by the density, and a rule that counted any absent dictionary
atom would name 88 of 200 released entries. The truncation arm therefore
requires silence, and a rule widened to any absence fails it.

Every arm is paired. A deleted interior atom fires and a deleted outward
branch does not. An empty model reports nothing, and a residue with no
atom at all classifies as a wholly absent fragment rather than as a hole.

The dictionary arms need a local Chemical Component Dictionary and nothing
else, so they run on a bare clone with CCP4. The arms built from a
released entry need `bench/cohort_files`, which is not tracked, and report
NOT RUN when it is absent rather than passing.

Run: ./.venv/bin/python tests/test_atom_connectivity.py
Exit 0 every arm that could run passed, 1 one failed, 2 nothing ran.
"""
from __future__ import annotations

import json
import os as _os
import pathlib
import sys as _sys

_sys.path.insert(0, _os.path.dirname(_os.path.dirname(
    _os.path.abspath(__file__))))

import gemmi                                                # noqa: E402

from depverdict.checks import entity                          # noqa: E402
from depverdict.checks.registry import Context                 # noqa: E402
from depverdict.ligand import ccd as ccdmod                    # noqa: E402

_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from check_source import severities_emitted                   # noqa: E402
from cannot_run import not_run, skip_types               # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
COHORT = ROOT / "bench" / "cohort_files"
SURVEY = ROOT / "bench" / "component_connectivity.json"


class NotRun(Exception):
    """An input this arm needs is absent, so it established nothing."""


def not_run_(reason: str):
    """This file's reason, through the one shared helper.

    Skips under pytest and raises NotRun for this file's own
    runner, so a machine lacking the dictionary sees NOT RUN
    rather than a failing suite on correct code.
    """
    not_run(reason, NotRun)
def _ccd():
    try:
        return ccdmod.shared()
    except ccdmod.CCDNotFound as e:
        not_run_(f"no Chemical Component Dictionary: {e}")


def _complete(code: str) -> set:
    """The set of heavy atom names a complete linked instance would carry."""
    D, _adj = entity.dictionary_fragment(_ccd().get(code))
    return D


# --------------------------------------------------------------- the arms

def test_a_deleted_interior_atom_is_a_hole():
    """LYS without CE leaves NZ bonded to nothing."""
    comp = _ccd().get("LYS")
    D = _complete("LYS")
    before = entity.classify_absence(comp, D)
    after = entity.classify_absence(comp, D - {"CE"})
    assert before["label"] == entity.COMPLETE, before
    assert after["label"] == entity.PRESENT_DISCONNECTED, after
    assert after["unsupported_atoms"] == [["NZ"]], after
    return f"COMPLETE -> {after['label']}, unsupported {after['unsupported_atoms']}"


def test_a_truncation_is_silent():
    """The negative control: cutting LYS at CB does not fire."""
    comp = _ccd().get("LYS")
    D = _complete("LYS")
    got = entity.classify_absence(comp, D - {"CG", "CD", "CE", "NZ"})
    assert got["label"] == entity.OUTWARD, got
    assert not got["unsupported_atoms"], got
    return f"truncated at CB -> {got['label']} (silent)"


def test_a_ring_interior_is_the_stated_limit():
    """One PHE ring atom is MULTI_ATTACH: a ring has two paths."""
    comp = _ccd().get("PHE")
    got = entity.classify_absence(comp, _complete("PHE") - {"CZ"})
    assert got["label"] == entity.MULTI_ATTACH, got
    return f"PHE without CZ -> {got['label']}, which this rule cannot see"


def test_a_residue_with_no_atom_is_not_a_hole():
    comp = _ccd().get("LYS")
    got = entity.classify_absence(comp, set())
    assert got["label"] == entity.FRAGMENT_ABSENT, got
    return f"no atom modelled -> {got['label']}"


def test_a_leaving_atom_is_not_an_absence():
    """OXT is lost on linking, so its absence is not read as an absence."""
    comp = _ccd().get("LYS")
    assert "OXT" not in _complete("LYS"), "OXT is in the linked set"
    got = entity.classify_absence(comp, _complete("LYS"))
    assert got["label"] == entity.COMPLETE, got
    nuc = _ccd().get("DG")
    assert "OP3" not in _complete("DG"), "OP3 is in the linked set"
    return "OXT and OP3 are excluded from the linked set"


def test_an_empty_model_reports_nothing_and_says_so_in_its_source():
    """ON NOTHING: SILENT, and the declaration is in the check's own source.

    Both halves are asserted, the behaviour and the declaration of it, so
    that the two cannot diverge.
    """
    st = gemmi.Structure()
    st.add_model(gemmi.Model("1"))
    ctx = Context(model_path="empty.cif", st=st, cif=None)
    got = entity.atom_connectivity(ctx)
    # Silent means that it accuses nothing, not that it returns an empty
    # list in every environment. Without a Chemical Component Dictionary
    # the check emits one UNCHECKED finding saying it did not run, because
    # a check that could not run is not a pass. The assertion therefore
    # excludes UNCHECKED findings, so that it holds on a machine with no
    # dictionary, such as a continuous-integration runner.
    accusing = [f for f in got if f.severity != "UNCHECKED"]
    assert accusing == [], [f.summary for f in accusing]
    assert all(f.measured is False for f in got), \
        "an UNCHECKED finding on an empty model must not claim a measurement"
    src = (ROOT / "depverdict" / "checks" / "entity.py").read_text()
    for phrase in ("ON NOTHING", "a model with no residues"):
        assert phrase in src, f"{phrase!r} is not declared in the source"
    return (f"no residues -> {len(accusing)} accusation(s), "
            f"{len(got) - len(accusing)} UNCHECKED, and the source declares "
            f"it")


def test_a_multi_fragment_component_is_not_accused_when_complete():
    """A complete model of a disconnected component classifies COMPLETE.

    The codes come from `bench/component_connectivity.json`, the uncapped
    survey, rather than from a list restated here: a dictionary that gains
    a multi-fragment component is then covered without this control
    changing. A rule demanding one connected piece would accuse each
    component that has more than one piece after its leaving atoms are
    dropped, and the arm requires at least one such component in the
    survey.
    """
    if not SURVEY.exists():
        not_run_(f"{SURVEY} is absent; run "
                     f"bench/survey_component_connectivity.py")
    rec = json.loads(SURVEY.read_text())
    codes = (rec["disconnected_as_defined"]
             + rec["disconnected_after_dropping_leaving_atoms"])
    assert codes, ("the survey found no multi-fragment component, so this "
                   "arm has nothing to assert and is NOT a pass")
    ccd = _ccd()
    accused_by_one_piece = 0
    for code in codes:
        comp = ccd.get(code)
        if comp is None:
            continue
        D, adj = entity.dictionary_fragment(comp)
        got = entity.classify_absence(comp, D)
        assert got["label"] == entity.COMPLETE, (code, got)
        if len(entity._pieces(D, adj)) > 1:
            accused_by_one_piece += 1
    assert accused_by_one_piece, (
        "no surveyed component has more than one piece after leaving atoms "
        "are dropped, so the per-piece comparison is not being tested")
    return (f"{len(codes)} multi-fragment component(s) classify COMPLETE; "
            f"a one-piece rule would accuse {accused_by_one_piece} of them")


def test_the_two_known_holes_in_the_cohort_are_found_and_nothing_else_is():
    """The real positives, and the entries that must stay silent.

    1KXM A/74 LYS models NZ with CE absent and 2ZNB A/51 MET models CE with
    CB, CG and SD absent, both at full occupancy, and the archive's own
    `_pdbx_unobs_or_zero_occ_atoms` names the absent atoms in each. 1A1Q
    is a declared CA-only model and 8F5G C/90 PHE keeps CG and drops the
    ring, and neither is reported. 1A0L is a further entry on which the
    check stays silent.
    """
    import depverdict.run as R
    _ccd()        # NOT RUN, not a false zero, where there is no dictionary
    want = {"1KXM": 1, "2ZNB": 1, "1A1Q": 0, "8F5G": 0, "1A0L": 0}
    missing = [k for k in want if not (COHORT / f"{k}.cif").exists()]
    if missing:
        not_run_(f"cohort files absent: {missing}")
    out = {}
    for code in sorted(want):
        ctx = R.build_context(str(COHORT / f"{code}.cif"))
        fs = [f for f in entity.atom_connectivity(ctx)
              if f.severity == "WARNING"]
        out[code] = len(fs)
        if fs:
            assert "bonded to nothing" in fs[0].evidence, fs[0].evidence
    assert out == want, out
    return f"findings per entry {out}"


def test_a_warning_is_the_ceiling():
    """Never BLOCKER: both demonstrated cases are released entries."""
    got = severities_emitted(entity.atom_connectivity)
    assert got <= {"WARNING", "UNCHECKED"}, (
        f"entity.atom_connectivity builds findings at {sorted(got)}. The "
        f"archive released both entries in which this fires, so anything "
        f"above WARNING asserts that OneDep rejects a file it has already "
        f"accepted")
    assert got == {"WARNING", "UNCHECKED"}, (
        f"both severities must be reachable; found {sorted(got)}")
    return f"the check builds findings at {sorted(got)} and nothing else"


ARMS = [v for k, v in sorted(globals().items()) if k.startswith("test_")]


_SKIPS = skip_types(NotRun)


def main() -> int:
    ran = passed = 0
    notrun, failed = [], []
    for fn in ARMS:
        name = fn.__name__[5:].replace("_", " ")
        try:
            detail = fn()
        # `_SKIPS` rather than `NotRun` alone. Under pytest the
        # signal is _pytest.outcomes.Skipped, which derives from
        # BaseException, so a clause naming only NotRun would not
        # catch it and the suite would exit with a traceback
        # instead of reporting NOT RUN.
        except _SKIPS as e:
            notrun.append(f"{name}: {e}")
            print(f"  NOT RUN  {name}\n             {e}")
            continue
        except AssertionError as e:
            ran += 1
            failed.append(f"{name}: {e}")
            print(f"  FAIL     {name}\n             {e}")
            continue
        except Exception as e:                              # noqa: BLE001
            # A control that raised did not pass. It is reported as a
            # failure with its exception rather than left to terminate
            # the suite, which would print a traceback and no summary.
            ran += 1
            failed.append(f"{name}: raised {type(e).__name__}: {e}")
            print(f"  FAIL     {name}\n             raised "
                  f"{type(e).__name__}: {e}")
            continue
        ran += 1
        passed += 1
        print(f"  PASS     {name}\n             {detail}")
    print(f"\n  {passed} of {ran} arms that could run passed; "
          f"{len(notrun)} could not run")
    print("  WHAT THIS DOES NOT CHECK: the rate at which the rule fires on "
          "entries outside the five named here, which is "
          "bench/measure_criteria_checks_cohort.py over all 200, and whether "
          "a ring interior absence exists in any of them, which "
          "connectivity alone cannot see.")
    if failed:
        return 1
    if not ran:
        print("  NOT A PASS: no arm ran, so nothing was established.")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
