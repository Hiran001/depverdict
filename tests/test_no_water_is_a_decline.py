# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A water placement that finds no water is a decline, not a failure.

`place_waters.place` raises `NothingToPlace` when every unmodelled lobe
is classified as something other than a water. That is a measurement,
and the run continues or ends on it as for any decline. A placement that
cannot run (`PlacementError`, for a map past the resolution limit) is
still a failed operation.
"""
from __future__ import annotations

import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import test_orchestrate_driver as T                            # noqa: E402

from depverdict.orchestrate import driver                         # noqa: E402
from depverdict.refine import place_waters as W                   # noqa: E402


def _raising(exc):
    def op(*, model, out_dir, **kw):
        raise exc
    return op


def test_no_water_found_is_a_decline_and_the_run_does_not_fail(
        tmp_path, monkeypatch):
    out = T.loop(tmp_path, monkeypatch, states=[T.brief(T.SYNTH)] * 3,
                 decisions=[T.decision()],
                 op=_raising(W.NothingToPlace(
                     "no lobe survived classification; 112 lobe(s) were "
                     "classified")))
    assert out["outcomes"] == [driver.DECLINED_ON_EVIDENCE], out["outcomes"]
    assert out["stop_reason"] == "declined_on_evidence", out["stop_reason"]
    assert "112 lobe(s)" in out["stop_detail"], out["stop_detail"]


def test_a_placement_that_cannot_run_is_still_a_failure(tmp_path,
                                                        monkeypatch):
    out = T.loop(tmp_path, monkeypatch, states=[T.brief(T.SYNTH)] * 3,
                 decisions=[T.decision()],
                 op=_raising(W.PlacementError("the map reaches 2.99 A")))
    assert out["outcomes"] == [driver.OPERATION_FAILED], out["outcomes"]
    assert out["stop_reason"] == "operation_failed", out["stop_reason"]
