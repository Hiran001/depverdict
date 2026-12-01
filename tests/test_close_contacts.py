#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Controls for `geometry.close_contacts`, principally its severity cap.

The check builds no finding above INFO. At the archive's own 2.2 Angstrom
trigger, 85 of 200 released entries carry an annotated heavy-atom contact,
and no bar down to 0.5 Angstrom has a false-positive rate of zero: the
narrowest still names 1LDP, whose two peptides modelled into one site at
full occupancy with blank altlocs are the entry's published result. The
cap is asserted from the source, because a run exercises only the branches
its fixture reaches and a higher severity could sit in a branch it does not
reach.

Every other arm is paired. A pair at 2.10 Angstrom is reported and the same
pair at 2.30 is not. A model with no contact reports that the scan ran, and
the same model without a cell reports that it did not.

Run: ./.venv/bin/python tests/test_close_contacts.py
Exit 0 every arm that could run passed, 1 one failed, 2 nothing ran.
"""
from __future__ import annotations

import os as _os
import pathlib
import sys as _sys
import tempfile

_sys.path.insert(0, _os.path.dirname(_os.path.dirname(
    _os.path.abspath(__file__))))
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

import gemmi                                                # noqa: E402

import depverdict.run as R                                    # noqa: E402
from check_source import severities_emitted                  # noqa: E402
from cannot_run import not_run, skip_types               # noqa: E402
from depverdict import ccp4                                    # noqa: E402
from depverdict.checks import contacts                         # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
COHORT = ROOT / "bench" / "cohort_files"


class NotRun(Exception):
    """An input this arm needs is absent, so it established nothing."""


def not_run_(reason: str):
    """This file's reason, through the one shared helper.

    Skips under pytest and raises NotRun for this file's own
    runner, so a machine lacking a cohort file sees NOT RUN
    rather than a red suite on correct code.
    """
    not_run(reason, NotRun)
_TWO_ATOMS = """data_t
_entry.id T
_cell.length_a 40.0
_cell.length_b 40.0
_cell.length_c 40.0
_cell.angle_alpha 90.0
_cell.angle_beta 90.0
_cell.angle_gamma 90.0
_symmetry.space_group_name_H-M 'P 1'
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.auth_seq_id
_atom_site.auth_asym_id
_atom_site.pdbx_PDB_model_num
HETATM 1 O O . HOH A 1 . ? 10.000 10.000 10.000 1.00 20.00 1 A 1
HETATM 2 O O . HOH B 2 . ? %(x).3f 10.000 10.000 1.00 20.00 2 B 1
"""


def _two_atom_model(tmp: pathlib.Path, separation: float,
                    cell: bool = True) -> pathlib.Path:
    """Two waters in different chains, exactly `separation` apart."""
    text = _TWO_ATOMS % {"x": 10.0 + separation}
    if not cell:
        text = "\n".join(ln for ln in text.splitlines()
                         if not ln.startswith(("_cell.", "_symmetry.")))
        text += "\n"
    p = tmp / f"pair_{separation:.2f}{'' if cell else '_nocell'}.cif"
    p.write_text(text)
    return p


def _scan(path: pathlib.Path) -> dict:
    return contacts.scan_close_contacts(R.build_context(str(path)))


def _findings(path: pathlib.Path, clashscore: bool | None = None) -> list:
    """The check's findings. `clashscore=None` leaves the default alone."""
    ctx = R.build_context(str(path))
    if clashscore is not None:
        ctx.standards[contacts.RUN_CLASHSCORE] = clashscore
    return contacts.close_contacts(ctx)


# --------------------------------------------------------------- the arms

def test_the_independent_arm_is_off_by_default_and_says_so():
    """The independent arm is opt-in, and its absence is reported.

    The arm shells out to `reduce` and the battery runs once per model, so
    it is off by default. Off, the local arm's finding states that the
    archive's own instrument was not run and names the flag that runs it.
    """
    with tempfile.TemporaryDirectory() as t:
        fs = _findings(_two_atom_model(pathlib.Path(t), 3.00))
    # The arm that was not asked for emits no UNCHECKED finding.
    # `report.verdict` names a check as not having run when any of its
    # findings is UNCHECKED, so an arm-level UNCHECKED would list this check
    # as not run on every run that did not ask for the arm.
    assert not [f for f in fs if f.severity == "UNCHECKED"], \
        [(f.severity, f.summary) for f in fs]
    local = [f for f in fs if "non-bonded heavy atoms" in f.summary]
    assert len(local) == 1 and local[0].severity == "INFO", \
        [(f.severity, f.summary) for f in fs]
    ev = local[0].evidence
    assert "clashscore was NOT measured" in ev, ev
    assert "--clashscore" in ev, ev
    assert "consistency statement" in ev, ev
    import inspect
    sig = inspect.signature(R.run)
    assert "standards" in sig.parameters, (
        "`depverdict.run.run` must accept the caller's standards, or the "
        "flag the evidence names cannot reach the check")
    from depverdict import report as _report
    named = _report.verdict({"findings": [f.as_dict() for f in fs],
                             "counts": {}, "inputs_intact": True}
                            )["checks_that_could_not_run_named"]
    assert "geometry.close_contacts" not in named, named
    return ("off by default -> the local arm reports it and names "
            "--clashscore, and the check is not listed as one that did "
            "not run")


def test_nothing_above_info_is_ever_built():
    """The severity cap: INFO and UNCHECKED are the only severities built.

    The basis is the 42.5 per cent of released entries that carry an
    annotated contact at the archive's trigger.
    """
    got = severities_emitted(contacts.close_contacts)
    assert got == {"INFO", "UNCHECKED"}, (
        f"geometry.close_contacts builds findings at {sorted(got)}. At the "
        f"archive's own 2.2 A trigger 85 of 200 released entries carry an "
        f"annotated contact, so a severity above INFO acts on 42.5 per "
        f"cent of correct work")
    body = (ROOT / "depverdict" / "checks" / "contacts.py").read_text()
    # The reason for the cap is stated beside the severity in the source.
    # The per-entry figures are not quoted in shipped source:
    # `bench/recount_cohort_rates.py` refuses a cohort figure no committed
    # artefact regenerates, and the archive's own annotation count is not
    # emitted by the three artefacts it reads. The source therefore carries
    # the reason and names the artefact that carries the figures.
    for phrase in ("false-positive rate of zero", "1LDP",
                   "bench/criteria_checks_cohort.json"):
        assert phrase in body, (
            f"{phrase!r} is not stated beside the severity, so the next "
            f"reader has no reason not to promote it")
    return f"the check builds findings at {sorted(got)} and nothing else"


def test_the_bar_fires_and_declines_on_demand():
    """2.10 A is reported, 2.30 A is not. The fixture sets the separation."""
    with tempfile.TemporaryDirectory() as t:
        tmp = pathlib.Path(t)
        under = _scan(_two_atom_model(tmp, 2.10))
        over = _scan(_two_atom_model(tmp, 2.30))
    assert under["n_pairs"] == 1, under
    assert over["n_pairs"] == 0, over
    assert under["worst_A"] == 2.1, under["worst_A"]
    return (f"2.10 A -> {under['n_pairs']} pair, 2.30 A -> "
            f"{over['n_pairs']} pairs")


def test_a_clean_model_says_it_looked_and_a_cell_less_one_says_it_did_not():
    """The two empty inputs are distinct states and are reported as such."""
    with tempfile.TemporaryDirectory() as t:
        tmp = pathlib.Path(t)
        clean = _findings(_two_atom_model(tmp, 3.00))
        nocell = _findings(_two_atom_model(tmp, 3.00, cell=False))
    local = [f for f in clean if "non-bonded heavy atoms" in f.summary]
    assert len(local) == 1 and local[0].severity == "INFO", \
        [(f.severity, f.summary) for f in clean]
    assert local[0].measured is True, local[0]
    assert "heavy atom(s) examined" in local[0].evidence, local[0].evidence
    blind = [f for f in nocell if "local contact scan did not run"
             in f.summary]
    assert len(blind) == 1 and blind[0].severity == "UNCHECKED", \
        [(f.severity, f.summary) for f in nocell]
    assert blind[0].measured is False, blind[0]
    return ("clean -> INFO measured with the atom count; no cell -> "
            "UNCHECKED, because a symmetry-blind scan returns zero and "
            "reads like a clean answer")


def test_the_subset_constraint_closes_and_can_be_broken():
    """The two arms must report the same kind of thing under one name."""
    got = contacts.assert_distance_form_is_a_subset()
    assert got["margin_A"] > 0, got
    saved = dict(contacts.VDW)
    try:
        contacts.VDW["XX"] = 1.29
        raised = False
        try:
            contacts.assert_distance_form_is_a_subset()
        except contacts.SubsetConstraintBroken:
            raised = True
        assert raised, ("adding a 1.29 A radius must break the subset "
                        "claim and did not")
    finally:
        contacts.VDW.clear()
        contacts.VDW.update(saved)
    contacts.assert_distance_form_is_a_subset()
    return (f"closes with {got['margin_A']} A to spare, "
            f"{got['smallest_radius_element']} at "
            f"{got['smallest_radius_A']} A deciding it; a 1.29 A radius "
            f"breaks it")


def test_every_candidate_lands_in_exactly_one_bucket():
    """The identity, driven with a doctored count so it can be seen to fail."""
    ok = {k: 0 for k in contacts.BUCKETS}
    ok["reported"] = 3
    ok["intra_residue"] = 7
    contacts.assert_buckets_account_for_every_candidate(ok, 10)
    for bad, examined in (({**ok, "reported": 4}, 10),
                          ({**ok, "surprise": 1}, 11)):
        raised = False
        try:
            contacts.assert_buckets_account_for_every_candidate(bad,
                                                                examined)
        except ValueError:
            raised = True
        assert raised, f"the identity accepted {bad} against {examined}"
    return "closes on a consistent count and raises on both defects"


def test_a_declared_link_category_that_yields_nothing_raises():
    """A link filter that cannot be applied raises.

    A file that names `_struct_conn` and yields no readable row is refused,
    because its declared disulfides and metal coordination would otherwise
    be reported as contacts.
    """
    with tempfile.TemporaryDirectory() as t:
        p = _two_atom_model(pathlib.Path(t), 3.00)
        p.write_text(p.read_text()
                     + "loop_\n_struct_conn.not_an_id\n_struct_conn.x\n"
                       "1 1\n")
        raised = ""
        try:
            _scan(p)
        except ValueError as e:
            raised = str(e)
    assert "NOT excluded" in raised, raised or "nothing raised"
    return "a named `_struct_conn` with no readable row raises"


def test_the_clashscore_arm_in_a_deprived_environment():
    """The clashscore arm on a machine with no CCP4.

    The locator's search roots are absolute paths in the module, so no
    environment variable can hide an installed copy. They are emptied,
    along with what `shutil.which` answers, which reproduces a
    continuous-integration runner with no CCP4.
    """
    import shutil
    saved_cand, saved_which = ccp4._candidates, shutil.which
    try:
        ccp4._candidates = lambda: []
        shutil.which = lambda *_a, **_k: None
        saved_env = {k: _os.environ.pop(k) for k in ("CCP4", "CINCL")
                     if k in _os.environ}
        try:
            with tempfile.TemporaryDirectory() as t:
                fs = _findings(_two_atom_model(pathlib.Path(t), 3.00),
                               clashscore=True)
        finally:
            _os.environ.update(saved_env)
    finally:
        ccp4._candidates, shutil.which = saved_cand, saved_which
    arm = [f for f in fs if "clashscore" in f.summary]
    assert len(arm) == 1, [(f.severity, f.summary) for f in fs]
    assert arm[0].severity == "UNCHECKED", arm[0]
    assert arm[0].measured is False, arm[0]
    assert "not a pass" in arm[0].evidence, arm[0].evidence
    local = [f for f in fs if "non-bonded heavy atoms" in f.summary]
    assert len(local) == 1 and local[0].severity == "INFO", \
        [(f.severity, f.summary) for f in fs]
    return ("no CCP4 -> the independent arm is UNCHECKED and the local "
            "arm still reports its lower bound")


def test_the_clashscore_arm_when_the_program_runs_and_says_nothing():
    """The FAILED state is reported differently from UNAVAILABLE.

    UNAVAILABLE means the programs are not reachable. FAILED means one is
    present, ran, and produced no number this can read. They need different
    advice: the first is an environment to set up, the second is a broken
    toolchain. `molprobity.clashscore` shells out to `reduce` and raises
    `KeyError: 'CCP4'` after printing its banner when the suite environment
    did not reach it, so its output carries no number. That is the state
    reproduced here.

    The failure is injected at the wrapper rather than by breaking an
    installation, because the branch under test is how the check reports a
    failure and not how MolProbity fails.
    """
    import depverdict.validate.molprobity as mp
    saved = mp.clashscore

    def _raises(*_a, **_k):
        raise mp.MolprobityFailed(
            "molprobity.clashscore printed its banner and no clashscore: "
            "KeyError 'CCP4'")

    try:
        mp.clashscore = _raises
        with tempfile.TemporaryDirectory() as t:
            fs = _findings(_two_atom_model(pathlib.Path(t), 3.00),
                           clashscore=True)
    finally:
        mp.clashscore = saved

    arm = [f for f in fs if "clashscore" in f.summary]
    assert len(arm) == 1, [(f.severity, f.summary) for f in fs]
    assert arm[0].severity == "UNCHECKED", arm[0]
    assert arm[0].measured is False, arm[0]
    # The two states are worded differently, because installing CCP4 is
    # the remedy for the unreachable case and does nothing for a program
    # that is present and broken.
    assert "printed no number" in arm[0].summary, arm[0].summary
    assert "not reachable" not in arm[0].summary, arm[0].summary
    assert "broken toolchain" in arm[0].fix, arm[0].fix
    assert "not a pass" in arm[0].evidence, arm[0].evidence
    # and the local arm is unaffected: it needs no MolProbity at all
    local = [f for f in fs if "non-bonded heavy atoms" in f.summary]
    assert len(local) == 1 and local[0].severity == "INFO", \
        [(f.severity, f.summary) for f in fs]
    return ("a present-but-silent MolProbity gives UNCHECKED naming a "
            "broken toolchain, distinct from the unreachable case, and the "
            "local arm still reports")


def test_the_archives_own_rows_are_recovered_on_a_real_entry():
    """A control from outside this package's own computation.

    8YSW carries its own `_pdbx_validate_close_contact` list, written by
    the archive, and the scan must recover every heavy-atom row of it. The
    tightest, `N PHE213` to `O3B NAD503` at 1.31 Angstrom, is named here
    so the arm fails if the bar is lowered or an exclusion widened.
    """
    p = COHORT / "8YSW.cif"
    if not p.exists():
        not_run_(f"{p} is absent")
    doc = gemmi.cif.read(str(p))
    blk = doc.sole_block()
    rows = set()
    for r in blk.find("_pdbx_validate_close_contact.",
                      ["id", "auth_atom_id_1", "auth_asym_id_1",
                       "auth_seq_id_1", "auth_atom_id_2", "auth_asym_id_2",
                       "auth_seq_id_2"]):
        a = (r.str(2), r.str(3), r.str(1).strip())
        b = (r.str(5), r.str(6), r.str(4).strip())
        rows.add(tuple(sorted([a, b])))
    assert rows, ("8YSW carries no close-contact row, so this arm has "
                  "nothing to compare and is NOT a pass")
    got = _scan(p)
    mine = {tuple(sorted([(e1[0], str(e1[1]), e1[3]),
                          (e2[0], str(e2[1]), e2[3])]))
            for (e1, e2), _sym in got["pairs"]}
    missed = rows - mine
    assert not missed, f"archive rows the scan did not recover: {missed}"
    worst = min(got["pairs"].values())
    assert abs(worst - 1.31) < 0.02, worst
    return (f"{len(rows)} archive rows recovered, {len(mine) - len(rows)} "
            f"extra, tightest {worst} A")


def test_a_released_entry_with_185_contacts_stays_at_info():
    """1LDP, the entry with the most contacts in the cohort, stays at INFO.

    Two different peptides modelled into one site as chains P and Q, every
    superposed atom at occupancy 1.00 with a blank altloc, which no
    occupancy or altloc rule separates. The superposition is the entry's
    published result: the archive annotated 185 contacts down to 0.12
    Angstrom and released it.
    """
    p = COHORT / "1LDP.cif"
    if not p.exists():
        not_run_(f"{p} is absent")
    fs = _findings(p)
    sev = {f.severity for f in fs}
    assert sev <= {"INFO", "UNCHECKED"}, \
        [(f.severity, f.summary) for f in fs]
    got = _scan(p)
    assert got["n_pairs"] > 150, got["n_pairs"]
    assert got["worst_A"] < 0.2, got["worst_A"]
    return (f"{got['n_pairs']} pairs, tightest {got['worst_A']} A, "
            f"severities {sorted(sev)}")


def test_a_residue_on_a_special_position_is_its_own_category():
    """2RTA's water on a special position, and the exclusion that follows.

    HOH183 O sits 0.85 Angstrom from its own symmetry image at occupancy
    1.00. An atom against its own image is not a pair of atoms, and the
    residues that do it are excluded. The exclusion is an inference about
    the residual extras rather than a measured narrowing, and the source
    labels it `INFERENCE` where it is declared.
    """
    p = COHORT / "2RTA.cif"
    if not p.exists():
        not_run_(f"{p} is absent")
    got = _scan(p)
    c = got["counts"]
    assert c["own_symmetry_image"] > 0, c
    assert c["special_position"] > 0, c
    body = (ROOT / "depverdict" / "checks" / "contacts.py").read_text()
    assert "INFERENCE" in body, (
        "the special-position exclusion was not measured against the "
        "cohort and must say so where it is declared")
    return (f"{c['own_symmetry_image']} self-image candidate(s), "
            f"{c['special_position']} pair(s) excluded with them")


ARMS = [v for k, v in sorted(globals().items()) if k.startswith("test_")]


_SKIPS = skip_types(NotRun)


def main() -> int:
    ran = passed = 0
    notrun, failed = [], []
    for fn in ARMS:
        name = fn.__name__[5:].replace("_", " ")
        try:
            detail = fn()
        # `_SKIPS` covers both signals. Under pytest the signal is
        # `_pytest.outcomes.Skipped`, which derives from BaseException
        # and which `except NotRun` alone does not catch.
        except _SKIPS as e:
            notrun.append(name)
            print(f"  NOT RUN  {name}\n             {e}")
            continue
        except AssertionError as e:
            ran += 1
            failed.append(name)
            print(f"  FAIL     {name}\n             {e}")
            continue
        except Exception as e:                              # noqa: BLE001
            # An arm that raises is reported as a failure with its
            # exception, so the remaining arms run and the summary is
            # still printed.
            ran += 1
            failed.append(name)
            print(f"  FAIL     {name}\n             raised "
                  f"{type(e).__name__}: {e}")
            continue
        ran += 1
        passed += 1
        print(f"  PASS     {name}\n             {detail}")
    print(f"\n  {passed} of {ran} arms that could run passed; "
          f"{len(notrun)} could not run")
    print("  WHAT THIS DOES NOT CHECK: the whole-cohort figure, which is "
          "bench/measure_criteria_checks_cohort.py over all 200 entries; "
          "whether MolProbity's clashscore is reproducible over the "
          "cohort; and any intra-residue collision, which the local arm "
          "excludes wholesale and is blind to by declaration.")
    if failed:
        return 1
    if not ran:
        print("  NOT A PASS: no arm ran, so nothing was established.")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
