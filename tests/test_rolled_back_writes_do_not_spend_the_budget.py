# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The cycle budget counts kept writes; the ceiling still ends every run.

A write the judge rolls back leaves the model as it was, so it does not
spend the budget (criteria version 15). The ceiling of
`cycle.CYCLE_CEILING_FACTOR` times the budget on all cycles is what ends a
run whose writes keep being refused.

No CCP4 is needed: the operation is the driver suite's stub, which writes a
real model, and the state briefs carry the values that make the judge keep
or roll back a cycle (a clashscore rise rolls it back).
"""
from __future__ import annotations

import pathlib as _pathlib
import sys as _sys

# The helpers are imported from sibling test files, so the tests directory
# and the repository root are put on the path whatever runs this file.
_HERE = _pathlib.Path(__file__).resolve().parent
_sys.path.insert(0, str(_HERE.parent))
_sys.path.insert(0, str(_HERE))

from test_orchestrate_driver import SYNTH, brief, decision, loop

from depverdict.orchestrate import driver
from depverdict.refine import cycle


def _states(clashscores):
    return [brief(SYNTH, clashscore=c) for c in clashscores]


def test_two_rolled_back_writes_leave_the_budget_for_two_kept_ones(
        tmp_path, monkeypatch):
    """Budget 2: two writes rolled back, then two kept.

    The input reads clashscore 4.20. The first two writes read 6.04 and are
    rolled back (the model and its state stay at 4.20); the next two read
    4.20 and are kept. Counting rolled-back writes against the budget would
    stop the run after the first two cycles with nothing kept.
    """
    states = _states([4.20, 6.04, 6.04, 4.20, 4.20, 4.20, 4.20])
    out = loop(tmp_path, monkeypatch, states=states,
               decisions=[decision(kwargs={"residue_index": i})
                          for i in range(6)],
               max_cycles=2)
    assert out["outcomes"][:2] == [driver.ROLLED_BACK, driver.ROLLED_BACK], \
        out["outcomes"]
    assert out["cycles_accepted"] == 2, out["outcomes"]
    assert out["cycles_run"] == 4, out["outcomes"]
    assert out["stop_reason"] == "budget", out["stop_reason"]
    assert "kept" in out["stop_detail"], out["stop_detail"]
    assert "2 write(s) rolled back are not counted" in out["stop_detail"], \
        out["stop_detail"]


def test_writes_that_are_always_rolled_back_end_at_the_ceiling(
        tmp_path, monkeypatch):
    """Every write rolled back: the run ends at the ceiling, not later.

    Budget 2, so the ceiling is `CYCLE_CEILING_FACTOR * 2` cycles. With
    rolled-back writes not counted, nothing but the ceiling can end this
    run, so this is the control that a run cannot loop.
    """
    ceiling = cycle.CYCLE_CEILING_FACTOR * 2
    states = _states([4.20] + [6.04] * (ceiling + 4))
    out = loop(tmp_path, monkeypatch, states=states,
               decisions=[decision(kwargs={"residue_index": i})
                          for i in range(ceiling + 4)],
               max_cycles=2)
    assert out["stop_reason"] == "budget", out["stop_reason"]
    assert out["cycles_run"] == ceiling, out["outcomes"]
    assert out["cycles_accepted"] == 0
    assert set(out["outcomes"]) == {driver.ROLLED_BACK}, out["outcomes"]
    assert "ceiling" in out["stop_detail"], out["stop_detail"]
    assert f"{ceiling} rolled back" in out["stop_detail"], out["stop_detail"]


def test_the_registered_text_says_kept_writes_count():
    """The criteria text a run registers states the rule it runs under."""
    assert cycle.CRITERIA_VERSION >= 15
    assert "kept" in cycle.CRITERIA["stop_when"]["budget"]
