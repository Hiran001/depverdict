# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""R-free against the run's input decides for every operation (criteria
version 14).

A kept cycle may raise the R-free of the run's input by at most
`cycle.R_FREE_AGAINST_INPUT_MAX_RISE`, as the package's own refinement
program measures both models. The criterion has its own verdict key, so
the rules that demote a verdict to advisory (a standard-geometry
correction, a correction toward the declared component, a refinement's
advisory scores) do not reach it. Where either R-free is missing the bar
is not applied, the cycle is judged by the other criteria, and the record
says so.

Each arm below rejects a cycle that a judge without the bar keeps, or
keeps one a judge with a looser bar would also keep and a stricter one
would not, so a judge that drops the criterion, demotes it, or compares
in floating point at the bar fails here. Nothing needs CCP4.
"""
from __future__ import annotations

import importlib.util
import pathlib

from depverdict.orchestrate import driver
from depverdict.refine import cycle

HERE = pathlib.Path(__file__).resolve().parent

# A local correction's measurement on both models, nothing worse.
SAME = {"clashing_pairs": 10, "rotamer_outliers": 17, "r_free": 0.2500,
        "clashscore": 4.0, "rotamer_outlier_percent": 1.0}


def _against(before, after, interval=0.0030):
    return {"before": before, "after": after, "interval": interval}


def test_the_bar_and_the_version():
    # Version 14 introduced the bar; version 15 changes only the budget.
    assert cycle.CRITERIA_VERSION == 15
    assert cycle.R_FREE_AGAINST_INPUT_MAX_RISE == 0.0005
    keys = [m["key"] for m in cycle.MEASURES]
    assert cycle.R_FREE_AGAINST_INPUT_KEY in keys


def test_a_local_correction_past_the_bar_is_rejected():
    """Inside every interval the earlier rules use, and still past the
    bar: a judge without the criterion keeps this cycle."""
    j = cycle.judge(SAME, SAME, r_free_interval=0.0030,
                    against_input=_against(0.2500, 0.2506))
    assert j["accepted"] is False, j["reasons"]
    assert j["failed_criteria"] == [cycle.R_FREE_AGAINST_INPUT_KEY]
    assert j["r_free_against_input_bar"]["applied"] is True
    assert j["r_free_against_input_bar"]["rise"] == 0.0006


def test_a_rise_equal_to_the_bar_in_the_printed_digits_is_kept():
    """0.2257 - 0.2252 is above 0.0005 in binary floating point; at the
    printed precision it is the bar, which keeps the cycle."""
    assert 0.2257 - 0.2252 > 0.0005
    j = cycle.judge(SAME, SAME, r_free_interval=0.0030,
                    against_input=_against(0.2252, 0.2257))
    assert j["accepted"] is True, j["reasons"]
    assert j["verdicts"][cycle.R_FREE_AGAINST_INPUT_KEY] == "PASS"


def test_a_standard_geometry_correction_is_not_exempt():
    """R-free against the cycle's own input is advisory for a correction of
    standard geometry; against the run's input it decides."""
    j = cycle.judge(SAME, {**SAME, "r_free": 0.2540}, r_free_interval=0.0010,
                    standard_geometry=True,
                    against_input=_against(0.2500, 0.2540, interval=None))
    assert j["verdicts"]["r_free"] == "ADVISORY"
    assert j["verdicts"][cycle.R_FREE_AGAINST_INPUT_KEY] == "FAIL"
    assert j["accepted"] is False, j["reasons"]


def test_a_correction_toward_the_declared_component_is_not_exempt():
    """The declared-composition rule demotes every comparison with the
    cycle's input to advisory; the comparison with the run's input is
    evaluated after it and still decides."""
    twin = {"ran": True, "identical_refinement": True,
            "measured": {"clashscore": 4.0, "r_free": 0.2500},
            "interval_against_corrected": 0.0030,
            "interval_against_input": 0.0030}
    j = cycle.judge(SAME, {**SAME, "r_free": 0.2510}, r_free_interval=0.0030,
                    declared_composition={"agrees": True},
                    paired_twin=twin,
                    against_input=_against(0.2500, 0.2510))
    assert j["verdicts"][cycle.R_FREE_AGAINST_INPUT_KEY] == "FAIL"
    assert cycle.R_FREE_AGAINST_INPUT_KEY in j["failed_criteria"]
    assert j["accepted"] is False


def test_a_refinement_inside_the_archive_tolerance_is_rejected_past_the_bar():
    """Version 13 lets a refinement spend up to the archive tolerance; the
    bar against the run's input is stricter."""
    def m(r):
        return {"molprobity_clashes": 30, "rotamer_outliers": 10,
                "ramachandran_outliers": 0, "clashing_pairs": 2,
                "r_free": r, "clashscore": 4.0,
                "rotamer_outlier_percent": 1.0}
    sg = {"compared": True, "before": 5, "after": 3, "new": [], "gone": []}
    j = cycle.judge(m(0.2500), {**m(0.2509), "molprobity_clashes": 25},
                    r_free_interval=0.0030, refinement=True,
                    standard_geometry_count=sg,
                    against_input=_against(0.2500, 0.2509))
    assert j["verdicts"]["r_free"] in ("PASS", "UNDECIDED"), j["verdicts"]
    assert j["verdicts"][cycle.R_FREE_AGAINST_INPUT_KEY] == "FAIL"
    assert j["accepted"] is False


def test_where_r_free_is_not_measured_the_bar_is_not_applied_and_said_so():
    """The other criteria decide, and the record names the absence."""
    j = cycle.judge(SAME, SAME, r_free_interval=0.0030,
                    against_input=_against(None, 0.2600))
    assert j["accepted"] is True, j["reasons"]
    bar = j["r_free_against_input_bar"]
    assert bar["applied"] is False
    assert "NOT APPLIED" in bar["why_not_applied"]
    assert cycle.R_FREE_AGAINST_INPUT_KEY in j["not_evaluated"]
    assert any("NOT APPLIED" in r for r in j["reasons"])


def test_r_free_against_the_input_alone_is_not_a_judgement():
    """Two R-free comparisons are still R-free alone."""
    j = cycle.judge({"r_free": 0.25}, {"r_free": 0.25},
                    r_free_interval=0.0030,
                    against_input=_against(0.25, 0.25))
    assert j["judged_on_r_free_alone"] is True
    assert j["accepted"] is False


def _harness():
    spec = importlib.util.spec_from_file_location(
        "drv_rfree_input", HERE / "test_orchestrate_driver.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_the_loop_rolls_back_past_the_bar_and_lists_unmeasured_kept_cycles(
        tmp_path, monkeypatch):
    """Through the driver: the first cycle raises R-free by 0.0006 against
    the run's input and is rolled back on this criterion alone; the second
    is kept with R-free unmeasured on its result and is listed in
    `r_free_bar_not_applied_on_kept_cycles`."""
    H = _harness()
    s = H.SYNTH
    if not s.is_file():
        import pytest
        pytest.skip("NOT RUN, not a pass: tests/synthetic/synthetic.cif is "
                    "absent; tests/make_synthetic.py builds it")
    states = [H.brief(s, r_free=0.2500),              # the run's input
              H.brief(s, r_free=0.2506),              # cycle 1, after
              H.brief(s, r_free=None)]                # cycle 2, after
    H.patch(monkeypatch, resolved=H.stub_resolved(), states=states)
    seq = [H.decision(operation_id="stub.first"),
           H.decision(operation_id="stub.second", kwargs={"residue_index": 1})]

    def choose(state, rows):
        return seq.pop(0) if seq else None
    choose.stops_with = "routes_exhausted"
    choose.why = {"because": "the test's decisions are spent"}
    rec = driver.run(str(s), choose, str(tmp_path / "run"),
                     reflections="data.mtz", secondary=False,
                     r_free_interval=0.0030, phase_gate=False)
    assert rec["outcomes"] == ["ROLLED_BACK", "ACCEPTED"], rec["outcomes"]
    rows = [__import__("json").loads(x) for x in
            pathlib.Path(rec["decision_log"]).read_text().splitlines()]
    assert rows[0]["verdict"]["failed_criteria"] == [
        cycle.R_FREE_AGAINST_INPUT_KEY]
    assert "R-free against the run's input" in rows[0]["why"]
    listed = rec["r_free_bar_not_applied_on_kept_cycles"]
    assert [e["iteration"] for e in listed] == [rows[1]["iteration"]]
    from depverdict import endtoend
    assert endtoend.loop_fields(rec)[
        "r_free_bar_not_applied_on_kept_cycles"] == listed
