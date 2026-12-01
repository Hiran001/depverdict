# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Work for a phase the run has left is recorded and the run carries on.

A solvent decision takes the run to the solvent phase; a planarity
decision then arrives, which belongs to the earlier geometry phase. It is
not run, it is recorded as left behind, and the next solvent decision is.
"""
from __future__ import annotations

import importlib.util
import pathlib

from depverdict.orchestrate import driver

HERE = pathlib.Path(__file__).resolve().parent


def _harness():
    spec = importlib.util.spec_from_file_location(
        "drv", HERE / "test_orchestrate_driver.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_a_late_correction_is_left_behind_and_the_run_goes_on(tmp_path,
                                                              monkeypatch):
    H = _harness()
    H.patch(monkeypatch, resolved=H.stub_resolved(),
            states=[H.brief(H.SYNTH) for _ in range(6)])
    seq = [H.decision(route="prune_solvent", kwargs={"residue_index": 1}),
           H.decision(route="planarity", where="A/5",
                      kwargs={"residue_index": 2}),
           H.decision(route="place_waters", kwargs={"residue_index": 3})]
    out = driver.run(str(H.SYNTH), lambda s, h: seq.pop(0) if seq else None,
                     str(tmp_path / "run"), reflections="data.mtz",
                     secondary=False, r_free_interval=0.0030)
    assert out["stop_reason"] != "phases_exhausted", out["stop_detail"]
    late = out["summary"]["left_behind_after_their_phase"] \
        if "summary" in out else out["left_behind_after_their_phase"]
    assert [x["route"] for x in late] == ["planarity"]
    assert late[0]["owned_by"] == "non_negotiable"
    assert out["cycles_run"] == 2, out.get("outcomes")
