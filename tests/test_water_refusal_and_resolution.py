# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Water placement: the gate's refusal is returned, and one resolution
comparison serves the policy and the operation.

When `refine.place_waters` raises on its own MolProbity gate's refusal,
the decision loop records a failed operation and stops the run. The refusal
is the gate working, and is returned as a record with nothing written, which the
loop reports as REFUSED_BY_OPERATION and goes on from.

Comparing the header's resolution (2.8) in the policy and the map's
(2.80003) in the operation with the same `> 2.8`, the policy chooses an
operation that then refuses at the boundary. Both compare through
`place_waters.beyond_the_resolution_limit`, at the header's two decimals.

Built here; nothing needs CCP4 or a network.
"""
from __future__ import annotations

import importlib.util
import inspect
import pathlib

from depverdict.orchestrate import policy
from depverdict.refine import place_waters as pw
from depverdict.validate import molprobity

HERE = pathlib.Path(__file__).resolve().parent


def _placement_helpers():
    spec = importlib.util.spec_from_file_location(
        "pw_tests", HERE / "test_place_waters.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_the_gate_s_refusal_is_returned_with_nothing_written(tmp_path,
                                                             monkeypatch):
    m = _placement_helpers()
    st = m.structure()
    a = m.planted_assessment(st, n=2)
    # MolProbity stands in here: the input's measurement, and the gate's
    # verdict on the write, which refuses. A runner without MolProbity runs
    # this arm as one with it does.
    monkeypatch.setattr(molprobity, "measure", lambda *x, **k: {
        "clashscore_detail": {"contact_lines": []}})
    monkeypatch.setattr(molprobity, "verdict_for_write", lambda *x, **k: {
        "verdict": molprobity.REFUSE,
        "why": "clashscore rose by 0.21 (planted by the control)"})
    rec = pw.place(str(m.MODEL), str(m.MODEL), str(tmp_path / "out"),
                   assessment=a, gate=True, prune_clashing=False)
    assert rec["output"] is None
    assert rec["state"] == "refused_by_its_molprobity_gate"
    assert len(rec["operations_applied"]) == 2
    assert rec["molprobity"]["verdict"] == molprobity.REFUSE
    assert "planted by the control" in rec["why"]
    written = [p for p in (tmp_path / "out").rglob("*.cif")]
    assert written == [], written


def test_one_resolution_comparison_at_the_header_s_precision():
    lim = pw.LOW_RESOLUTION_LIMIT_A
    assert not pw.beyond_the_resolution_limit(lim)
    assert not pw.beyond_the_resolution_limit(lim + 0.00003)
    assert not pw.beyond_the_resolution_limit(lim + 0.00006)
    assert pw.beyond_the_resolution_limit(lim + 0.01)
    # The policy's branch decides through the same function.
    assert "beyond_the_resolution_limit" in inspect.getsource(policy._s15)
    assert "beyond_the_resolution_limit" in inspect.getsource(pw.assess)


def test_the_refusals_name_their_scope():
    assert pw.MapNotCurrent.scope == "RUN_EVIDENCE"
    assert pw.ResolutionBeyondTheLimit.scope == "ROUTE"
    assert issubclass(pw.ResolutionBeyondTheLimit, pw.PlacementError)
