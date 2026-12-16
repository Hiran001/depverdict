# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A rolled-back cycle's printed reason names every check that failed.

The reason a cycle was rolled back is written to its row of
`decision_log.jsonl` (`why`) and to `DECISION_LOG.md`. It is built from the
judge's reasons by `driver.failed_reasons`: each reason is attributed to the
criterion whose printed name opens it (the longest such name), and every
failed criterion contributes its reasons, or its key where it owns none.
What each arm establishes:

  * **Two failed checks are both named.** A zone correction that pushes a
    restraint of its zone past the collateral bar AND raises R-free against
    the run's input by more than the bar fails both criteria. The printed
    reason names both: the pushed restraint and the R-free rise. The zone
    criteria write their reasons as their name and a colon, so a reason is
    attributed on a name followed by a space or a colon.
  * **A failed check is named by its reason, not by its key.** At a bar
    that admits the rise, the zone criterion alone fails, and the reason
    prints its sentence (the restraint pushed), not the bare key.
  * **A single failure prints exactly its sentence.** A cycle that fails
    only R-free against the run's input prints the prefix and that
    criterion's one sentence, nothing else.
  * **A passing criterion's sentence is not printed among the failing.**
    "R-free" opens the sentence of the criterion "R-free against the run's
    input"; a cycle that fails the first and passes the second prints the
    first criterion's sentences and not the second's. Every sentence the
    failed criterion owns is printed, including its comparison with the
    run's input on the pair's interval, which is part of it.
  * **Every failed criterion of a real verdict is represented.** On a
    verdict from `cycle.judge` itself, each failed criterion owns a printed
    reason or is named by its key.

Nothing needs CCP4: the operation is a stub, the states are stand-ins, and
the contact count at the moved atoms is supplied.
"""
from __future__ import annotations

import importlib.util
import json
import pathlib

import pytest

from depverdict.orchestrate import driver
from depverdict.refine import cycle

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
SYNTH = ROOT / "tests" / "synthetic" / "synthetic.cif"
KEY = cycle.R_FREE_AGAINST_INPUT_KEY
ZONE = "zone_restraints_kept_inside_collateral_z"
PUSHED = "A/4 angle CB-OG-HG Z +4.47 to +11.18"
PREFIX = "a criterion the operation does not optimise got worse: "


def _harness():
    spec = importlib.util.spec_from_file_location(
        "drv_failed_reasons", HERE / "test_orchestrate_driver.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _need_synthetic():
    if not SYNTH.is_file():
        pytest.skip("NOT RUN, not a pass: tests/synthetic/synthetic.cif is "
                    "absent; tests/make_synthetic.py builds it")


def _zone_row():
    """One applied zone correction that brought its target in and pushed
    one restraint of its zone past the collateral bar."""
    return {"correction_route": cycle.ZONE_ROUTE, "chain": "A", "seqid": 3,
            "icode": "", "op": "angle", "atoms": ["CB", "CA", "C"],
            "z_before_unrounded": 5.09, "z_after_unrounded": 0.40,
            "collateral": {
                "restraints_of_the_zone_pushed_past_collateral_z": [PUSHED],
                "peptide_link_restraints_pushed_past_collateral_z": [],
                "restraints_of_the_zone_not_measured": [],
                "peptide_link_restraints_not_measured": []}}


def _contacts_unchanged(*a, **k):
    return {"counted": True, "worsened": [], "n_worsened": 0,
            "difference": 0, "added": [], "gone": [],
            "before": {"n": 3}, "after": {"n": 3},
            "deepen_at_least_A": cycle.ZONE_CONTACT_DEEPEN_A,
            "bar": cycle.ZONE_CONTACT_BAR}


def _run(tmp_path, monkeypatch, name, r_free_values, *, zone, **run_kw):
    """One or more cycles through `driver.run`, each a stub operation; the
    states are the run's input and each cycle's result, in order."""
    H = _harness()
    states = [H.brief(SYNTH, r_free=v) for v in r_free_values]

    def op(*, model, out_dir, **kw):
        rec = H.stub_call(model=model, out_dir=out_dir)
        if zone:
            rec["operations_applied"] = [_zone_row()]
        return rec
    H.patch(monkeypatch, resolved=H.stub_resolved(op), states=states)
    monkeypatch.setattr(cycle, "zone_contacts", _contacts_unchanged)
    seq = [H.decision(operation_id=f"stub.op{i}")
           for i in range(len(r_free_values) - 1)]

    def choose(state, rows):
        return seq.pop(0) if seq else None
    choose.stops_with = "routes_exhausted"
    choose.why = {"because": "the test's decisions are spent"}
    rec = driver.run(str(SYNTH), choose, str(tmp_path / name),
                     reflections="data.mtz", secondary=False,
                     r_free_interval=0.0030, phase_gate=False, **run_kw)
    rows = [json.loads(x) for x in
            pathlib.Path(rec["decision_log"]).read_text().splitlines()]
    md = (tmp_path / name / "DECISION_LOG.md").read_text()
    return rec, rows, md


def test_two_failed_checks_are_both_named(tmp_path, monkeypatch):
    _need_synthetic()
    rec, rows, md = _run(tmp_path, monkeypatch, "both",
                         [0.2503, 0.2521], zone=True)
    row = rows[0]
    assert row["outcome"] == "ROLLED_BACK", (row["outcome"], row["why"])
    assert set(row["verdict"]["failed_criteria"]) == {ZONE, KEY}, \
        row["verdict"]["failed_criteria"]
    why = row["why"]
    assert PUSHED in why, why
    assert ("R-free against the run's input 0.2503 -> 0.2521 (+0.0018), "
            "past the 0.0005") in why, why
    assert PUSHED in md and "(+0.0018), past the 0.0005" in md


def test_a_failed_check_is_named_by_its_reason_not_its_key(tmp_path,
                                                           monkeypatch):
    _need_synthetic()
    rec, rows, md = _run(tmp_path, monkeypatch, "relaxed",
                         [0.2503, 0.2521], zone=True,
                         r_free_max_rise=0.0020)
    row = rows[0]
    assert row["verdict"]["failed_criteria"] == [ZONE], \
        row["verdict"]["failed_criteria"]
    assert row["outcome"] == "ROLLED_BACK", row["why"]
    assert PUSHED in row["why"], row["why"]
    assert row["why"] != PREFIX + ZONE, row["why"]


def test_a_single_failure_prints_exactly_its_sentence(tmp_path, monkeypatch):
    _need_synthetic()
    rec, rows, md = _run(tmp_path, monkeypatch, "single",
                         [0.2500, 0.2506], zone=False)
    row = rows[0]
    assert row["verdict"]["failed_criteria"] == [KEY]
    assert row["why"] == (
        PREFIX + "R-free against the run's input 0.2500 -> 0.2506 "
        "(+0.0006), past the 0.0005 a kept cycle may add to the input's "
        "R-free, whatever the operation"), row["why"]


def test_a_passing_criterion_s_sentence_is_not_printed_among_the_failing():
    verdict = cycle.judge(
        {"r_free": 0.2400, "clashscore": 4.0},
        {"r_free": 0.2440, "clashscore": 4.0},
        r_free_interval=0.0030,
        against_input={"before": 0.2500, "after": 0.2440,
                       "interval": 0.0030})
    assert "r_free" in verdict["failed_criteria"], verdict["failed_criteria"]
    assert KEY not in verdict["failed_criteria"]
    passing = [r for r in verdict["reasons"]
               if r.startswith("R-free against the run's input")]
    assert passing, verdict["reasons"]
    printed = driver.failed_reasons(verdict)
    assert not set(passing) & set(printed), printed
    assert any(r.startswith("R-free 0.2400 -> 0.2440") or
               r.startswith("R-free rises") for r in printed), printed


def test_every_failed_criterion_of_a_real_verdict_is_represented():
    zg = cycle.zone_geometry({"operations_applied": [_zone_row()]})
    verdict = cycle.judge(
        {"r_free": 0.2503, "clashscore": 4.0, "rotamer_outlier_percent": 1.0},
        {"r_free": 0.2521, "clashscore": 4.6, "rotamer_outlier_percent": 1.0},
        r_free_interval=0.0030,
        zone_contacts=_contacts_unchanged(), zone_geometry=zg,
        against_input={"before": 0.2503, "after": 0.2521,
                       "interval": 0.0030})
    failed = verdict["failed_criteria"]
    assert {ZONE, KEY, "clashscore"} <= set(failed), failed
    printed = driver.failed_reasons(verdict)
    for k in failed:
        name = driver._name_of(k)
        assert k in printed or any(
            p.startswith(name + " ") or p.startswith(name + ":")
            for p in printed), (k, printed)
